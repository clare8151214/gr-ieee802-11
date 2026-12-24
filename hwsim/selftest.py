#!/usr/bin/env python3
"""End-to-end check of hwsim_bridge.py without any SDR.

Receive path: UDP beacons -> bridge -> must show up on the monitor interface.
Inject path:  frame injected on the monitor interface -> bridge -> must arrive
              on UDP with a correct FCS.

Run as root with mac80211_hwsim loaded:  ./selftest.py [iface]
"""
import os
import socket
import struct
import subprocess
import sys
import time
import zlib

from scapy.all import AsyncSniffer, Dot11, Dot11Beacon, Dot11Deauth, Dot11Elt, RadioTap, sendp

IFACE = sys.argv[1] if len(sys.argv) > 1 else 'wlan0'
CHANNEL = 6
SSID = 'HWSIM-BRIDGE-TEST'
BSSID = '02:de:ad:be:ef:01'
RX_PORT, TX_PORT = 52001, 52002
HERE = os.path.dirname(os.path.abspath(__file__))


def sh(*cmd):
    subprocess.run(cmd, check=True)


def main():
    if os.geteuid() != 0:
        sys.exit('run as root')
    sh('ip', 'link', 'set', IFACE, 'down')
    sh('iw', 'dev', IFACE, 'set', 'type', 'monitor')
    sh('ip', 'link', 'set', IFACE, 'up')
    sh('iw', 'dev', IFACE, 'set', 'channel', str(CHANNEL))

    tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx_sock.bind(('127.0.0.1', TX_PORT))
    tx_sock.settimeout(0.5)
    bridge = subprocess.Popen([sys.executable, os.path.join(HERE, 'hwsim_bridge.py'), '--iface', IFACE,
                               '--stats', '0', '-v'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok = True
    try:
        time.sleep(1.0)
        if bridge.poll() is not None:
            print(bridge.stdout.read())
            sys.exit('FAIL: bridge exited')

        # ---- receive path ----
        beacon = bytes(Dot11(type=0, subtype=8, addr1='ff:ff:ff:ff:ff:ff', addr2=BSSID, addr3=BSSID) /
                       Dot11Beacon(cap='ESS') / Dot11Elt(ID='SSID', info=SSID) /
                       Dot11Elt(ID='Rates', info=b'\x8c\x12\x98\x24\xb0\x48\x60\x6c') /
                       Dot11Elt(ID='DSset', info=bytes([CHANNEL])))
        sniffer = AsyncSniffer(iface=IFACE, lfilter=lambda p: p.haslayer(Dot11Beacon))
        sniffer.start()
        time.sleep(0.5)
        feed = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        for _ in range(10):
            feed.sendto(beacon, ('127.0.0.1', RX_PORT))
            time.sleep(0.05)
        time.sleep(0.5)
        got = [p for p in sniffer.stop() if p[Dot11].addr2 == BSSID]
        if got:
            p = got[0]
            rt = p[RadioTap]
            print('PASS receive: %d/10 beacons seen on %s, ssid=%r, radiotap rate=%s signal=%s freq=%s' % (
                len(got), IFACE, p[Dot11Elt].info.decode(), getattr(rt, 'Rate', None),
                getattr(rt, 'dBm_AntSignal', None), getattr(rt, 'ChannelFrequency', None)))
        else:
            ok = False
            print('FAIL receive: no beacon seen on %s' % IFACE)

        # ---- inject path ----
        deauth = (Dot11(type=0, subtype=12, addr1='ff:ff:ff:ff:ff:ff', addr2=BSSID, addr3=BSSID) /
                  Dot11Deauth(reason=7))
        want = bytes(deauth)
        while True:                      # drain anything the kernel sent on its own
            try:
                tx_sock.recv(65535)
            except socket.timeout:
                break
        sendp(RadioTap() / deauth, iface=IFACE, count=3, inter=0.05, verbose=False)
        seen = []
        end = time.time() + 2.0
        while time.time() < end:
            try:
                seen.append(tx_sock.recv(65535))
            except socket.timeout:
                pass
        good = [d for d in seen if d[:-4] == want and d[-4:] == struct.pack('<I', zlib.crc32(want))]
        if len(good) == 3:
            print('PASS inject: 3/3 injected frames reached UDP %d with a valid FCS' % TX_PORT)
        else:
            ok = False
            print('FAIL inject: %d datagrams, %d matching (first: %s)' % (
                len(seen), len(good), seen[0].hex() if seen else '-'))
    finally:
        bridge.terminate()
        out = bridge.communicate(timeout=5)[0]
        print('--- bridge log ---')
        print(out.strip())
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
