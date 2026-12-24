#!/usr/bin/env python3
"""Bridge an SDR 802.11 PHY (gr-ieee802-11) to a mac80211_hwsim radio.

mac80211_hwsim creates a real wlanX interface. Once a userspace program
registers with it over generic netlink (the "wmediumd" API), the kernel
hands every frame the radio transmits to that program, and accepts frames
from it as if they had been received over the air. This bridge is that
program:

    SDR receive  -> UDP --rx-port -> HWSIM_CMD_FRAME -> wlanX (monitor mode)
    wlanX inject -> HWSIM_CMD_FRAME -> UDP --tx-addr -> SDR transmit

Each UDP datagram is one MPDU. Received MPDUs come without FCS (what
gr-ieee802-11's decode_mac emits); transmitted MPDUs get an FCS appended
(what the mapper block expects), unless --tx-no-fcs is given. With --rx-meta
each received datagram carries per-frame signal, rate and frequency in front
of the MPDU, which is what sdr_rx.py sends.

Setup (root):
    modprobe mac80211_hwsim radios=1
    iw dev wlan0 set type monitor && ip link set wlan0 up
    iw dev wlan0 set channel 6
    ./hwsim_bridge.py --iface wlan0

Limits that come from the kernel side: frames shorter than a 3-address
header (ACK, CTS, RTS) are rejected by mac80211_hwsim, and nothing here
can answer within SIFS, so anything that needs an ACK will not get one.
"""
import argparse
import errno
import os
import re
import select
import socket
import struct
import subprocess
import sys
import time
import zlib

NETLINK_GENERIC = 16
SOL_NETLINK = 270
NETLINK_NO_ENOBUFS = 5
SO_RCVBUFFORCE = 33
NLMSG_ERROR = 2
NLM_F_REQUEST = 1
NLM_F_ACK = 4
GENL_ID_CTRL = 16
CTRL_CMD_GETFAMILY = 3
CTRL_ATTR_FAMILY_ID = 1
CTRL_ATTR_FAMILY_NAME = 2

HWSIM_FAMILY = 'MAC80211_HWSIM'
HWSIM_VERSION = 1
HWSIM_CMD_REGISTER = 1
HWSIM_CMD_FRAME = 2
HWSIM_CMD_TX_INFO_FRAME = 3
HWSIM_ATTR_ADDR_RECEIVER = 1
HWSIM_ATTR_ADDR_TRANSMITTER = 2
HWSIM_ATTR_FRAME = 3
HWSIM_ATTR_FLAGS = 4
HWSIM_ATTR_RX_RATE = 5
HWSIM_ATTR_SIGNAL = 6
HWSIM_ATTR_TX_INFO = 7
HWSIM_ATTR_COOKIE = 8
HWSIM_ATTR_FREQ = 19
HWSIM_TX_CTL_NO_ACK = 2
HWSIM_TX_STAT_ACK = 4

MIN_FRAME = 24      # sizeof(struct ieee80211_hdr_3addr); hwsim rejects shorter
MAX_FRAME = 2352    # IEEE80211_MAX_DATA_LEN + header, upper bound hwsim accepts

RATES_2G = [1, 2, 5.5, 11, 6, 9, 12, 18, 24, 36, 48, 54]
RATES_5G = [6, 9, 12, 18, 24, 36, 48, 54]

SUBTYPES = {
    (0, 0): 'assoc-req', (0, 1): 'assoc-resp', (0, 4): 'probe-req', (0, 5): 'probe-resp',
    (0, 8): 'beacon', (0, 10): 'disassoc', (0, 11): 'auth', (0, 12): 'deauth', (0, 13): 'action',
    (1, 11): 'rts', (1, 12): 'cts', (1, 13): 'ack', (2, 0): 'data', (2, 4): 'null', (2, 8): 'qos-data',
}


def nla(atype, payload):
    length = 4 + len(payload)
    return struct.pack('=HH', length, atype) + payload + b'\0' * (-length % 4)


def parse_attrs(buf):
    out = {}
    off = 0
    while off + 4 <= len(buf):
        length, atype = struct.unpack_from('=HH', buf, off)
        if length < 4:
            break
        out[atype & 0x3FFF] = buf[off + 4:off + length]
        off += (length + 3) & ~3
    return out


def describe(frame):
    if len(frame) < 2:
        return 'short'
    fc = frame[0]
    name = SUBTYPES.get(((fc >> 2) & 3, fc >> 4), 'type%d/sub%d' % ((fc >> 2) & 3, fc >> 4))
    addr2 = ':'.join('%02x' % b for b in frame[10:16]) if len(frame) >= 16 else '-'
    return '%s ta=%s len=%d' % (name, addr2, len(frame))


class Genl:
    def __init__(self):
        self.sock = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, NETLINK_GENERIC)
        for opt in (SO_RCVBUFFORCE, socket.SO_RCVBUF):
            try:
                self.sock.setsockopt(socket.SOL_SOCKET, opt, 8 << 20)
                break
            except OSError:
                continue
        self.sock.bind((0, 0))
        self.pid = self.sock.getsockname()[0]
        self.seq = 0

    def send(self, family, cmd, attrs, flags=NLM_F_REQUEST, version=HWSIM_VERSION):
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        payload = struct.pack('=BBH', cmd, version, 0) + attrs
        hdr = struct.pack('=IHHII', 16 + len(payload), family, flags, self.seq, self.pid)
        self.sock.send(hdr + payload)
        return self.seq

    def recv(self):
        """Return a list of (nlmsg_type, cmd, attrs_or_errno) from one datagram."""
        data = self.sock.recv(1 << 17)
        out = []
        off = 0
        while off + 16 <= len(data):
            length, mtype, _flags, seq, _pid = struct.unpack_from('=IHHII', data, off)
            if length < 16:
                break
            body = data[off + 16:off + length]
            if mtype == NLMSG_ERROR:
                out.append((mtype, seq, struct.unpack_from('=i', body)[0]))
            elif len(body) >= 4:
                out.append((mtype, body[0], parse_attrs(body[4:])))
            off += (length + 3) & ~3
        return out

    def wait_ack(self, seq, timeout=2.0):
        end = time.time() + timeout
        while time.time() < end:
            if not select.select([self.sock], [], [], max(0.0, end - time.time()))[0]:
                break
            for mtype, a, b in self.recv():
                if mtype == NLMSG_ERROR and a == seq:
                    return b
        raise TimeoutError('no netlink ack')

    def resolve(self, name):
        seq = self.send(GENL_ID_CTRL, CTRL_CMD_GETFAMILY,
                        nla(CTRL_ATTR_FAMILY_NAME, name.encode() + b'\0'), version=1)
        end = time.time() + 2.0
        while time.time() < end:
            if not select.select([self.sock], [], [], 0.5)[0]:
                continue
            for mtype, a, b in self.recv():
                if mtype == NLMSG_ERROR and a == seq:
                    raise OSError(-b, 'generic netlink family %s not found (is the module loaded?)' % name)
                if mtype == GENL_ID_CTRL and CTRL_ATTR_FAMILY_ID in b:
                    return struct.unpack('=H', b[CTRL_ATTR_FAMILY_ID][:2])[0]
        raise TimeoutError('no reply resolving %s' % name)


def radio_addr(iface):
    """hwsim identifies a radio by its second address: the phy address with 0x40 set."""
    with open('/sys/class/net/%s/phy80211/macaddress' % iface) as f:
        mac = bytearray(int(x, 16) for x in f.read().strip().split(':'))
    mac[0] |= 0x40
    return bytes(mac)


def iface_freq(iface):
    """Current centre frequency of the interface in MHz, or None."""
    try:
        out = subprocess.run(['iw', 'dev', iface, 'info'], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r'channel \d+ \((\d+) MHz\)', out)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--iface', default='wlan0', help='hwsim interface to serve (default wlan0)')
    ap.add_argument('--rx-port', type=int, default=52001, help='UDP port to receive decoded MPDUs on')
    ap.add_argument('--rx-bind', default='127.0.0.1')
    ap.add_argument('--rx-has-fcs', action='store_true', help='incoming MPDUs end with an FCS; strip it')
    ap.add_argument('--rx-meta', action='store_true',
                    help="datagrams start with sdr_rx.py's 8-byte header: 'HWSM', signal dBm (int8), "
                         'rate in 500 kbit/s units (uint8), frequency MHz (uint16 LE); these override '
                         '--signal, --rate and --sdr-freq per frame')
    ap.add_argument('--tx-addr', default='127.0.0.1:52002', help='where to send MPDUs the interface transmits')
    ap.add_argument('--tx-no-fcs', action='store_true', help='do not append an FCS to transmitted MPDUs')
    ap.add_argument('--rate', type=float, default=6, help='rate in Mbit/s reported for received frames')
    ap.add_argument('--signal', type=int, default=-50, help='signal in dBm reported for received frames')
    ap.add_argument('--sdr-freq', type=int, default=0,
                    help='MHz the SDR is tuned to; frames are dropped while the interface is on another channel')
    ap.add_argument('--assume-ack', action='store_true', help='report every transmitted frame as acknowledged')
    ap.add_argument('--stats', type=float, default=5.0, help='seconds between stat lines (0 = off)')
    ap.add_argument('-v', '--verbose', action='store_true', help='log every frame')
    args = ap.parse_args()

    if os.geteuid() != 0:
        sys.exit('must run as root (hwsim netlink needs CAP_NET_ADMIN)')
    try:
        receiver = radio_addr(args.iface)
    except OSError as e:
        sys.exit('%s is not a wireless interface: %s' % (args.iface, e))

    tx_host, tx_port = args.tx_addr.rsplit(':', 1)
    tx_dst = (tx_host, int(tx_port))
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    udp.bind((args.rx_bind, args.rx_port))

    nl = Genl()
    family = nl.resolve(HWSIM_FAMILY)
    err = nl.wait_ack(nl.send(family, HWSIM_CMD_REGISTER, b'', NLM_F_REQUEST | NLM_F_ACK))
    if err:
        sys.exit('HWSIM_CMD_REGISTER failed: %s' % os.strerror(-err))
    try:
        nl.sock.setsockopt(SOL_NETLINK, NETLINK_NO_ENOBUFS, 1)
    except OSError:
        pass

    freq = iface_freq(args.iface)
    print('bridge up: iface=%s radio=%s freq=%s rx=udp:%s:%d tx=udp:%s:%d' % (
        args.iface, ':'.join('%02x' % b for b in receiver), freq, args.rx_bind, args.rx_port, *tx_dst), flush=True)

    c = dict(rx=0, rx_short=0, rx_offchan=0, rx_rejected=0, tx=0, tx_err=0)
    last_poll = last_stats = time.time()
    signal_u32 = struct.pack('=I', args.signal & 0xFFFFFFFF)

    while True:
        ready = select.select([nl.sock, udp], [], [], 0.5)[0]
        now = time.time()
        if now - last_poll >= 1.0:
            last_poll = now
            new = iface_freq(args.iface)
            if new != freq:
                print('iface channel: %s -> %s MHz' % (freq, new), flush=True)
                freq = new
        if args.stats and now - last_stats >= args.stats:
            last_stats = now
            print('stats ' + ' '.join('%s=%d' % kv for kv in c.items()), flush=True)

        if udp in ready:
            frame = udp.recv(65535)
            rate, sig, sdr_freq = args.rate, signal_u32, args.sdr_freq
            if args.rx_meta:
                if len(frame) < 8 or frame[:4] != b'HWSM':
                    c['rx_short'] += 1
                    continue
                s, r, sdr_freq = struct.unpack_from('<bBH', frame, 4)
                rate, sig, frame = r / 2, struct.pack('=I', s & 0xFFFFFFFF), frame[8:]
            if args.rx_has_fcs:
                frame = frame[:-4]
            if not MIN_FRAME <= len(frame) <= MAX_FRAME:
                c['rx_short'] += 1
            elif sdr_freq and freq != sdr_freq:
                c['rx_offchan'] += 1
            else:
                rates = RATES_5G if (freq or 0) > 4000 else RATES_2G
                idx = rates.index(rate) if rate in rates else rates.index(6)
                nl.send(family, HWSIM_CMD_FRAME,
                        nla(HWSIM_ATTR_ADDR_RECEIVER, receiver) + nla(HWSIM_ATTR_FRAME, frame) +
                        nla(HWSIM_ATTR_RX_RATE, struct.pack('=I', idx)) + nla(HWSIM_ATTR_SIGNAL, sig))
                c['rx'] += 1
                if args.verbose:
                    print('rx  ' + describe(frame), flush=True)

        if nl.sock in ready:
            try:
                msgs = nl.recv()
            except OSError as e:
                if e.errno != errno.ENOBUFS:
                    raise
                msgs = []
            for mtype, a, b in msgs:
                if mtype == NLMSG_ERROR:
                    if b:
                        c['rx_rejected'] += 1
                        if c['rx_rejected'] <= 5:
                            print('kernel rejected a frame: %s' % os.strerror(-b), flush=True)
                    continue
                if mtype != family or a != HWSIM_CMD_FRAME or HWSIM_ATTR_FRAME not in b:
                    continue
                frame = b[HWSIM_ATTR_FRAME]
                flags = struct.unpack('=I', b.get(HWSIM_ATTR_FLAGS, b'\0\0\0\0')[:4])[0]
                out = frame if args.tx_no_fcs else frame + struct.pack('<I', zlib.crc32(frame))
                try:
                    udp.sendto(out, tx_dst)
                    c['tx'] += 1
                except OSError:
                    c['tx_err'] += 1
                if args.verbose:
                    f = b.get(HWSIM_ATTR_FREQ)
                    print('tx  %s freq=%s' % (describe(frame), struct.unpack('=I', f[:4])[0] if f else '?'), flush=True)
                # tell mac80211 what happened to the frame so it can free it
                if HWSIM_ATTR_COOKIE in b and HWSIM_ATTR_TX_INFO in b and HWSIM_ATTR_ADDR_TRANSMITTER in b:
                    if args.assume_ack or flags & HWSIM_TX_CTL_NO_ACK:
                        flags |= HWSIM_TX_STAT_ACK
                    nl.send(family, HWSIM_CMD_TX_INFO_FRAME,
                            nla(HWSIM_ATTR_ADDR_TRANSMITTER, b[HWSIM_ATTR_ADDR_TRANSMITTER]) +
                            nla(HWSIM_ATTR_FLAGS, struct.pack('=I', flags)) +
                            nla(HWSIM_ATTR_SIGNAL, signal_u32) +
                            nla(HWSIM_ATTR_TX_INFO, b[HWSIM_ATTR_TX_INFO]) +
                            nla(HWSIM_ATTR_COOKIE, b[HWSIM_ATTR_COOKIE]))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
