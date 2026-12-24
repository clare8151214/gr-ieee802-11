/*
 * Copyright (C) 2013, 2016 Bastian Bloessl <bloessl@ccs-labs.org>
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
#ifndef INCLUDED_IEEE802_11_FAST_SYNC_SHORT_H
#define INCLUDED_IEEE802_11_FAST_SYNC_SHORT_H

#include <gnuradio/block.h>
#include <ieee802_11/api.h>

namespace gr {
namespace ieee802_11 {

/*!
 * \brief Short-preamble detection straight from raw samples.
 *
 * Does in one pass what the receive chain otherwise builds from a DC blocker,
 * a delay, a conjugate, a multiply, two moving averages, a magnitude, a
 * magnitude-squared, a divide and sync_short. The output is the same stream
 * sync_short produces: the samples of each detected frame, frequency
 * corrected, with a "wifi_start" tag at the first one.
 *
 * dc_length is the length of the DC blocker in front of the correlator
 * (the short form of gr::filter::dc_blocker_cc); 0 leaves the DC offset in.
 */
class IEEE802_11_API fast_sync_short : virtual public block
{
public:
    typedef std::shared_ptr<fast_sync_short> sptr;
    static sptr make(double threshold,
                     unsigned int min_plateau,
                     unsigned int dc_length = 32,
                     bool log = false,
                     bool debug = false);
};

} // namespace ieee802_11
} // namespace gr

#endif /* INCLUDED_IEEE802_11_FAST_SYNC_SHORT_H */
