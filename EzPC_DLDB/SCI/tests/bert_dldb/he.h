/*
HE instance
- Only support BFV for now
*/
#ifndef HE_H__
#define HE_H__

#include "LinearHE/utils-HE.h"
#include <fstream>
#include <iostream>
#include <thread>
#include <math.h>

using namespace sci;
using namespace std;
using namespace seal;

class HE
{
public:

    int party;
    NetIO *io;

    size_t poly_modulus_degree;
    // uint64_t plain_mod;
    // plain_mod / 2
    // uint64_t plain_mod_2;

    double scale;

    SEALContext *context;
	Encryptor *encryptor;
	Decryptor *decryptor;
	Evaluator *evaluator;
	// BatchEncoder *encoder;  // for BFV
    CKKSEncoder *encoder; // for CKKS
	GaloisKeys *gal_keys;
	RelinKeys *relin_keys;
	Ciphertext *zero;



    
    HE();
    HE(int party,
        NetIO* io,
        size_t poly_modulus_degree, 
        vector<int> coeff_bit_sizes);
    
    size_t slot_count() const {        // ★ 方便 BERT 那边用
        return encoder->slot_count();
    }

    void encode(const vector<uint64_t> &values, Plaintext &pt) const;
    void encode(const vector<int64_t> &values, Plaintext &pt) const;
    void encode(const vector<double> &values, Plaintext &pt) const;
    void decode(const Plaintext &pt, vector<uint64_t> &dest) const;
    void decode(const Plaintext &pt, vector<int64_t> &dest) const;
    void decode(const Plaintext &pt, vector<double> &dest) const;
    
    ~HE();
	
};

#endif