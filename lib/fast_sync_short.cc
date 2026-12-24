/*
 * Copyright (C) 2013, 2016 Bastian Bloessl <bloessl@ccs-labs.org>
 * Copyright (C) 2026 Johnson Cheng <46043005+clare8151214@users.noreply.github.com>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#include "utils.h"
#include <gnuradio/io_signature.h>
#include <ieee802_11/fast_sync_short.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace gr::ieee802_11;

static const int MIN_GAP = 480;
static const int MAX_SAMPLES = 540 * 80;

// the correlator of the receive chain: lag, and the two window lengths
static const unsigned int LAG = 16;
static const unsigned int COR_WINDOW = 48;
static const unsigned int POW_WINDOW = 64;

// The DC offset that is taken off the samples of a frame is the DC blocker's
// moving average from this many samples before the frame was detected. The
// short preamble is 160 samples and detection happens somewhere inside it, so
// that average lies in the gap before the frame, where there is only noise.
static const unsigned int DC_LOOKBACK = 176;

class fast_sync_short_impl : public fast_sync_short
{

public:
    fast_sync_short_impl(double threshold,
                         unsigned int min_plateau,
                         unsigned int dc_length,
                         bool log,
                         bool debug)
        : block("fast_sync_short",
                gr::io_signature::make(1, 1, sizeof(gr_complex)),
                gr::io_signature::make(1, 1, sizeof(gr_complex))),
          d_log(log),
          d_debug(debug),
          d_state(SEARCH),
          d_plateau(0),
          d_freq_offset(0),
          d_copied(0),
          MIN_PLATEAU(min_plateau),
          d_threshold_sq(threshold * threshold),
          DC_LENGTH(dc_length),
          d_dc_scale(dc_length ? 1.0 / dc_length : 0.0),
          d_n(0),
          d_dc1_r(0),
          d_dc1_i(0),
          d_dc2_r(0),
          d_dc2_i(0),
          d_cor_r(0),
          d_cor_i(0),
          d_pow_sum(0),
          d_frame_dc_r(0),
          d_frame_dc_i(0),
          d_rot_r(1),
          d_rot_i(0),
          d_step_r(1),
          d_step_i(0)
    {
        // One ring length for every history: the longest look-back plus one.
        unsigned int size = 1;
        while (size < std::max(DC_LENGTH + DC_LOOKBACK, POW_WINDOW) + 1) {
            size <<= 1;
        }
        d_mask = size - 1;
        for (std::vector<float>* ring : { &d_raw_r,
                                          &d_raw_i,
                                          &d_mean_r,
                                          &d_mean_i,
                                          &d_sig_r,
                                          &d_sig_i,
                                          &d_prod_r,
                                          &d_prod_i,
                                          &d_pow }) {
            ring->assign(size, 0.0f);
        }

        set_tag_propagation_policy(block::TPP_DONT);
    }

    int general_work(int noutput_items,
                     gr_vector_int& ninput_items,
                     gr_vector_const_void_star& input_items,
                     gr_vector_void_star& output_items)
    {

        const gr_complex* in = (const gr_complex*)input_items[0];
        gr_complex* out = (gr_complex*)output_items[0];

        const int ninput = ninput_items[0];
        int i = 0;
        int o = 0;

        // This loop runs for every input sample, so its state lives in locals
        // (members would be reloaded after each store to out), the histories
        // are split into real and imaginary floats, and there is no division
        // and no library complex multiply in it. The running sums are double:
        // what is added to them is later subtracted bit for bit, so they do
        // not drift.
        const unsigned int mask = d_mask;
        const unsigned int D = DC_LENGTH;
        const double dc_scale = d_dc_scale;
        const double threshold_sq = d_threshold_sq;
        float* const raw_r = d_raw_r.data();
        float* const raw_i = d_raw_i.data();
        float* const mean_r = d_mean_r.data();
        float* const mean_i = d_mean_i.data();

        float* const sig_r = d_sig_r.data();
        float* const sig_i = d_sig_i.data();
        float* const prod_r = d_prod_r.data();
        float* const prod_i = d_prod_i.data();
        float* const pwr = d_pow.data();
        unsigned int n = d_n;
        double dc1_r = d_dc1_r, dc1_i = d_dc1_i, dc2_r = d_dc2_r, dc2_i = d_dc2_i;
        float frame_dc_r = d_frame_dc_r, frame_dc_i = d_frame_dc_i;
        double cor_r = d_cor_r, cor_i = d_cor_i, pow_sum = d_pow_sum;
        double rot_r = d_rot_r, rot_i = d_rot_i, step_r = d_step_r, step_i = d_step_i;
        bool copying = d_state == COPY;
        unsigned int plateau = d_plateau;
        int copied = d_copied;

        // Every input sample updates the running sums, so a sample is only
        // taken while there is room to copy it out should it be needed.
        while (i < ninput && o < noutput_items) {

            float x_r = in[i].real();
            float x_i = in[i].imag();
            const unsigned int now = n & mask;

            // Detection works on x, the input behind a DC blocker (the short
            // form of gr::filter::dc_blocker_cc: the sample in the middle
            // minus a moving average of a moving average). That blocker is
            // wide enough to keep slow wander around DC from triggering the
            // detector, and wide enough to reach the subcarriers next to DC.
            // So it is not what gets passed on: see where a frame starts.
            if (D) {
                const unsigned int old = (n - D) & mask;
                dc1_r += double(x_r) - raw_r[old];
                dc1_i += double(x_i) - raw_i[old];
                raw_r[now] = x_r;
                raw_i[now] = x_i;
                const float m_r = float(dc1_r * dc_scale);
                const float m_i = float(dc1_i * dc_scale);
                dc2_r += double(m_r) - mean_r[old];
                dc2_i += double(m_i) - mean_i[old];
                mean_r[now] = m_r;
                mean_i[now] = m_i;
                const unsigned int mid = (n - (D - 1)) & mask;
                x_r = raw_r[mid] - float(dc2_r * dc_scale);
                x_i = raw_i[mid] - float(dc2_i * dc_scale);
            }

            // sum over 48 samples of x[n] * conj(x[n - 16]), and over 64 of |x[n]|^2
            const unsigned int lagged = (n - LAG) & mask;
            const float lag_r = sig_r[lagged];
            const float lag_i = sig_i[lagged];
            const float p_r = x_r * lag_r + x_i * lag_i;
            const float p_i = x_i * lag_r - x_r * lag_i;
            const unsigned int cor_old = (n - COR_WINDOW) & mask;
            cor_r += double(p_r) - prod_r[cor_old];
            cor_i += double(p_i) - prod_i[cor_old];
            prod_r[now] = p_r;
            prod_i[now] = p_i;
            const float energy = x_r * x_r + x_i * x_i;
            pow_sum += double(energy) - pwr[(n - POW_WINDOW) & mask];
            pwr[now] = energy;
            sig_r[now] = x_r;
            sig_i[now] = x_i;
            // the input at the instant the lagged detection sample stands for,
            // and where the DC blocker stood before a frame that is found now
            const unsigned int source = (n - (D - 1) - LAG) & mask;
            const unsigned int before = n - DC_LOOKBACK;
            n++;

            // |cor| / pow_sum > threshold, without the square root and the division
            const bool above =
                cor_r * cor_r + cor_i * cor_i > threshold_sq * pow_sum * pow_sum;

            bool start = false;
            if (!above) {
                plateau = 0;
            } else if (plateau < MIN_PLATEAU) {
                plateau++;
            } else if (!copying || copied > MIN_GAP) {
                // a frame starts here; or, while copying, there's another frame
                start = true;
            }

            if (start) {
                copying = true;
                copied = 0;
                // this sample is the first one of the frame: sync_short looks at it
                // a second time, which counts it in the plateau again
                plateau = 1;
                d_freq_offset = float(std::atan2(cor_i, cor_r) / 16);
                // the frame is rotated back by freq_offset per sample
                rot_r = 1;
                rot_i = 0;
                step_r = std::cos(double(d_freq_offset));
                step_i = -std::sin(double(d_freq_offset));
                // the DC blocker's moving average of its moving average, as it
                // was then: only needed here, so it is summed up here
                double sum_r = 0;
                double sum_i = 0;
                for (unsigned int k = 0; k < D; k++) {
                    sum_r += mean_r[(before - k) & mask];
                    sum_i += mean_i[(before - k) & mask];
                }
                frame_dc_r = float(sum_r * dc_scale);
                frame_dc_i = float(sum_i * dc_scale);
                tag_frame(nitems_written(0) + o, nitems_read(0) + i);
            }

            i++;
            if (!copying) {
                continue;
            }

            // What is passed on is the input itself with one DC value per frame
            // taken off, so that no subcarrier is attenuated. Without a DC
            // blocker it is exactly what sync_short passes on.
            float pass_r = lag_r;
            float pass_i = lag_i;
            if (D) {
                pass_r = raw_r[source] - frame_dc_r;
                pass_i = raw_i[source] - frame_dc_i;
            }
            out[o] = gr_complex(float(pass_r * rot_r - pass_i * rot_i),
                                float(pass_r * rot_i + pass_i * rot_r));
            const double next_r = rot_r * step_r - rot_i * step_i;
            rot_i = rot_r * step_i + rot_i * step_r;
            rot_r = next_r;
            o++;
            copied++;

            if (copied == MAX_SAMPLES) {
                copying = false;
            }
        }

        d_n = n;
        d_dc1_r = dc1_r;
        d_dc1_i = dc1_i;
        d_dc2_r = dc2_r;
        d_dc2_i = dc2_i;
        d_frame_dc_r = frame_dc_r;
        d_frame_dc_i = frame_dc_i;
        d_cor_r = cor_r;
        d_cor_i = cor_i;
        d_pow_sum = pow_sum;
        d_rot_r = rot_r;
        d_rot_i = rot_i;
        d_step_r = step_r;
        d_step_i = step_i;
        d_state = copying ? COPY : SEARCH;
        d_plateau = plateau;
        d_copied = copied;

        consume_each(i);
        return o;
    }

    void tag_frame(uint64_t item, uint64_t input_item)
    {
        dout << "SHORT Frame!" << std::endl;
        mylog("frame start at in: {} out: {}", item, input_item);

        const pmt::pmt_t key = pmt::string_to_symbol("wifi_start");
        const pmt::pmt_t value = pmt::from_double(d_freq_offset);
        const pmt::pmt_t srcid = pmt::string_to_symbol(name());
        add_item_tag(0, item, key, value, srcid);
    }

private:
    const bool d_log;
    const bool d_debug;
    enum { SEARCH, COPY } d_state;
    unsigned int d_plateau;
    float d_freq_offset;
    int d_copied;
    const unsigned int MIN_PLATEAU;
    const double d_threshold_sq;
    const unsigned int DC_LENGTH;
    const double d_dc_scale;

    // histories, all indexed by the sample counter d_n
    unsigned int d_mask;
    unsigned int d_n;
    std::vector<float> d_raw_r, d_raw_i;   // input, for the DC blocker and for passing on
    std::vector<float> d_mean_r, d_mean_i; // first moving average of the DC blocker

    std::vector<float> d_sig_r, d_sig_i;   // input behind the DC blocker, for the lag
    std::vector<float> d_prod_r, d_prod_i; // x[n] * conj(x[n - 16])
    std::vector<float> d_pow;              // |x[n]|^2

    // running sums
    double d_dc1_r, d_dc1_i;
    double d_dc2_r, d_dc2_i;
    double d_cor_r, d_cor_i;
    double d_pow_sum;

    // DC offset taken off the frame being copied
    float d_frame_dc_r, d_frame_dc_i;

    // frequency correction of the frame being copied
    double d_rot_r, d_rot_i;
    double d_step_r, d_step_i;
};

fast_sync_short::sptr fast_sync_short::make(double threshold,
                                            unsigned int min_plateau,
                                            unsigned int dc_length,
                                            bool log,
                                            bool debug)
{
    return gnuradio::get_initial_sptr(
        new fast_sync_short_impl(threshold, min_plateau, dc_length, log, debug));
}
