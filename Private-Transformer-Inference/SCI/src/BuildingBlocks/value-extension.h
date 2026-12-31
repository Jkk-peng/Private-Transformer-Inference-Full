/*
Authors: Mayank Rathee
Copyright:
Copyright (c) 2021 Microsoft Research
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#ifndef ZERO_EXT_H__
#define ZERO_EXT_H__

#include "BuildingBlocks/aux-protocols.h"
#include "Millionaire/millionaire.h"

class XTProtocol {
public:
  sci::IOPack *iopack;
  sci::OTPack *otpack;
  TripleGenerator *triple_gen;
  MillionaireProtocol *millionaire;
  AuxProtocols *aux;
  int party;

  // Constructor
  XTProtocol(int party, sci::IOPack *iopack, sci::OTPack *otpack);

  // Destructor
  ~XTProtocol();

  void z_extend(int32_t dim, uint64_t *inA, uint64_t *outB, int32_t bwA,
                int32_t bwB, uint8_t *msbA = nullptr);

  void s_extend(int32_t dim, uint64_t *inA, uint64_t *outB, int32_t bwA,
                int32_t bwB, uint8_t *msbA = nullptr);
  
  //By xts
  void z_prime2ring(int32_t dim, uint64_t *inA, uint64_t *outB,
                          uint64_t Q, int32_t bwB);

  // BLB §C.4 Π_Ext^{q, 2^bwB} -- field-to-ring with SIGN correction.
  // Equivalent to z_prime2ring (BumbleBee unsigned version) followed by an
  // exact ceil(Q/2)-threshold correction that adds (2^bwB - Q) to the share
  // sum whenever the underlying Z_q value is signed-negative.  This matches the
  // SiRNN/BLB definition: the share-sum mod 2^bwB equals the SIGNED VALUE at
  // ell=bwB (i.e. encoded_signed if positive, encoded_signed + 2^bwB if
  // negative), as opposed to the UNSIGNED Z_Q embedding (encoded_signed + Q
  // for negative values) that z_prime2ring produces.
  void s_prime2ring(int32_t dim, uint64_t *inA, uint64_t *outB,
                          uint64_t Q, int32_t bwB);
};

#endif // ZERO_EXT_H__
