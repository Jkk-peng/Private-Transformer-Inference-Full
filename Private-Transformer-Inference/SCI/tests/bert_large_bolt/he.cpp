#include "he.h"
#include <cstdlib>
template<typename T> void write_to_file(std::string filename, T data)
{
    std::ofstream file(filename);
    // printf("data size:%ld\n",data.size());
    // fflush(stdout);
    for (size_t i = 0; i < data.size(); ++i)
    {
        file << data[i];
        if (i != data.size() - 1)  // 不在最后一个元素后添加逗号
        {
            file << ",";
        }
    }
    file.close();
}

template<typename T> std::vector<T> read_from_file2(std::string filename)
{
    std::vector<T> data;
    std::ifstream file(filename);
    std::string line;
    while (std::getline(file, line, ','))
    {
        std::istringstream iss(line);
        T value;
        iss >> value;
        data.push_back(value);
    }
    file.close();
    return data;
}
HE::HE(int party,
        NetIO* io,
        size_t poly_modulus_degree, 
        vector<int> coeff_bit_sizes, 
        uint64_t plain_mod){
    this->party = party;
    this->poly_modulus_degree = poly_modulus_degree;
    this->io = io;
	this->plain_mod = plain_mod;
	this->plain_mod_2 = (plain_mod -1) / 2;

    // Generate keys
    EncryptionParameters parms(scheme_type::bfv);

	parms.set_poly_modulus_degree(poly_modulus_degree);
	parms.set_coeff_modulus(
		CoeffModulus::Create(poly_modulus_degree, coeff_bit_sizes));
	parms.set_plain_modulus(plain_mod);

	context = new SEALContext(parms, true, seal::sec_level_type::tc128);
	encoder = new BatchEncoder(*context);
	evaluator = new Evaluator(*context);

	if (party == BOB) {
		KeyGenerator keygen(*context);
		SecretKey sec_key = keygen.secret_key();
		PublicKey pub_key;
		keygen.create_public_key(pub_key);
		GaloisKeys gal_keys_;
		keygen.create_galois_keys(gal_keys_);
		RelinKeys relin_keys_;
		keygen.create_relin_keys(relin_keys_);

		stringstream os;
		pub_key.save(os);
		uint64_t pk_size = os.tellp();
		gal_keys_.save(os);
		uint64_t gk_size = (uint64_t)os.tellp() - pk_size;
		relin_keys_.save(os);
		uint64_t rk_size = (uint64_t)os.tellp() - pk_size - gk_size;

		string keys_ser = os.str();
		io->send_data(&pk_size, sizeof(uint64_t));
		io->send_data(&gk_size, sizeof(uint64_t));
		io->send_data(&rk_size, sizeof(uint64_t));
		io->send_data(keys_ser.c_str(), pk_size + gk_size + rk_size);

		stringstream os_sk;
		sec_key.save(os_sk);
		uint64_t sk_size = os_sk.tellp();
		string keys_ser_sk = os_sk.str();
		io->send_data(&sk_size, sizeof(uint64_t));
		io->send_data(keys_ser_sk.c_str(), sk_size);

		encryptor = new Encryptor(*context, pub_key);
		decryptor = new Decryptor(*context, sec_key);
	}
	else // party == ALICE
	{
		uint64_t pk_size;
		uint64_t gk_size;
		uint64_t rk_size;
		io->recv_data(&pk_size, sizeof(uint64_t));
		io->recv_data(&gk_size, sizeof(uint64_t));
		io->recv_data(&rk_size, sizeof(uint64_t));
		char *key_share = new char[pk_size + gk_size + rk_size];
		io->recv_data(key_share, pk_size + gk_size + rk_size);
		stringstream is;
		PublicKey pub_key;
		is.write(key_share, pk_size);
		pub_key.load(*context, is);
		gal_keys = new GaloisKeys();
		is.write(key_share + pk_size, gk_size);
		gal_keys->load(*context, is);
		relin_keys = new RelinKeys();
		is.write(key_share + pk_size + gk_size, rk_size);
		relin_keys->load(*context, is);
		delete[] key_share;

		uint64_t sk_size;
		io->recv_data(&sk_size, sizeof(uint64_t));
		char *key_share_sk = new char[sk_size];
		io->recv_data(key_share_sk, sk_size);
		stringstream is_sk;
		SecretKey sec_key;
		is_sk.write(key_share_sk, sk_size);
		sec_key.load(*context, is_sk);
		delete[] key_share_sk;
		decryptor = new Decryptor(*context, sec_key);

		encryptor = new Encryptor(*context, pub_key);
		vector<uint64_t> pod_matrix(poly_modulus_degree, 0ULL);
		Plaintext tmp;
		encoder->encode(pod_matrix, tmp);
		zero = new Ciphertext;
		encryptor->encrypt(tmp, *zero);
	}
    cout << "> HE instance initialized: " << endl;
    cout << "-> Poly Mod Degree: " << poly_modulus_degree << endl;
    cout << "-> Coeff Mod: " ;
	for(auto mod: coeff_bit_sizes){
		cout << mod << " ";
	}
	cout << endl;
    cout << "-> Plaintext Mod: " << plain_mod 
        << "(" << int (log2(plain_mod)) << " bits)" << endl;  
    cout << endl;
}


HE::HE(int party,
        NetIO* io,
        size_t poly_modulus_degree, 
        vector<int> coeff_bit_sizes, 
        uint64_t plain_mod_bit, bool bit){
    this->party = party;
    this->poly_modulus_degree = poly_modulus_degree;
    this->io = io;
    // Generate keys
    EncryptionParameters parms(scheme_type::bfv);

	parms.set_poly_modulus_degree(poly_modulus_degree);
	parms.set_coeff_modulus(
		CoeffModulus::Create(poly_modulus_degree, coeff_bit_sizes));
	auto seal_plain_mod = PlainModulus::Batching(poly_modulus_degree, plain_mod_bit);
	parms.set_plain_modulus(seal_plain_mod);
	this->plain_mod = seal_plain_mod.value();
	this->plain_mod_2 = (plain_mod -1) / 2;
	context = new SEALContext(parms, true, seal::sec_level_type::tc128);
	encoder = new BatchEncoder(*context);
	evaluator = new Evaluator(*context);

	if (party == BOB) {
		KeyGenerator keygen(*context);
		SecretKey sec_key = keygen.secret_key();
		PublicKey pub_key;
		keygen.create_public_key(pub_key);
		GaloisKeys gal_keys_;
		keygen.create_galois_keys(gal_keys_);
		RelinKeys relin_keys_;
		keygen.create_relin_keys(relin_keys_);

		stringstream os;
		pub_key.save(os);
		uint64_t pk_size = os.tellp();
		gal_keys_.save(os);
		uint64_t gk_size = (uint64_t)os.tellp() - pk_size;
		relin_keys_.save(os);
		uint64_t rk_size = (uint64_t)os.tellp() - pk_size - gk_size;

		string keys_ser = os.str();
		io->send_data(&pk_size, sizeof(uint64_t));
		io->send_data(&gk_size, sizeof(uint64_t));
		io->send_data(&rk_size, sizeof(uint64_t));
		io->send_data(keys_ser.c_str(), pk_size + gk_size + rk_size);

		stringstream os_sk;
		sec_key.save(os_sk);
		uint64_t sk_size = os_sk.tellp();
		string keys_ser_sk = os_sk.str();
		io->send_data(&sk_size, sizeof(uint64_t));
		io->send_data(keys_ser_sk.c_str(), sk_size);

		encryptor = new Encryptor(*context, pub_key);
		decryptor = new Decryptor(*context, sec_key);
	}
	else // party == ALICE
	{
		uint64_t pk_size;
		uint64_t gk_size;
		uint64_t rk_size;
		io->recv_data(&pk_size, sizeof(uint64_t));
		io->recv_data(&gk_size, sizeof(uint64_t));
		io->recv_data(&rk_size, sizeof(uint64_t));
		char *key_share = new char[pk_size + gk_size + rk_size];
		io->recv_data(key_share, pk_size + gk_size + rk_size);
		stringstream is;
		PublicKey pub_key;
		is.write(key_share, pk_size);
		pub_key.load(*context, is);
		gal_keys = new GaloisKeys();
		is.write(key_share + pk_size, gk_size);
		gal_keys->load(*context, is);
		relin_keys = new RelinKeys();
		is.write(key_share + pk_size + gk_size, rk_size);
		relin_keys->load(*context, is);
		delete[] key_share;

		uint64_t sk_size;
		io->recv_data(&sk_size, sizeof(uint64_t));
		char *key_share_sk = new char[sk_size];
		io->recv_data(key_share_sk, sk_size);
		stringstream is_sk;
		SecretKey sec_key;
		is_sk.write(key_share_sk, sk_size);
		sec_key.load(*context, is_sk);
		delete[] key_share_sk;
		decryptor = new Decryptor(*context, sec_key);

		encryptor = new Encryptor(*context, pub_key);
		vector<uint64_t> pod_matrix(poly_modulus_degree, 0ULL);
		Plaintext tmp;
		encoder->encode(pod_matrix, tmp);
		zero = new Ciphertext;
		encryptor->encrypt(tmp, *zero);
	}
    cout << "> HE instance initialized: " << endl;
    cout << "-> Poly Mod Degree: " << poly_modulus_degree << endl;
    cout << "-> Coeff Mod: " ;
	for(auto mod: coeff_bit_sizes){
		cout << mod << " ";
	}
	cout << endl;
    cout << "-> Plaintext Mod: " << plain_mod 
        << "(" << int (log2(plain_mod)) << " bits)" << endl;  
    cout << endl;
}



// 本地decode(不含intt，因为intt->fft需要一次模数转换) 不改变输入的位宽与scale，输入维度是多项式度数N，输出N/2个元素
vector<HE_CKKS::scalar_t> HE_CKKS::ckks_decode(vector<HE_CKKS::complex_t> x, int degree, bool half){
	if(half){
		vector<HE_CKKS::scalar_t> y(degree);
		vector<HE_CKKS::complex_t> complex_y(degree/2);
		complex_y = this->fft(x, degree, false);
		// puts("image");
		for(int i =0; i < degree/2; i++){
			y[i] = complex_y[matrix_reps_index_map_[i]].real();
			y[i+degree/2] = complex_y[matrix_reps_index_map_[i]].imag();
			// y[i] = complex_y[i].real();
			// cout<< complex_y[i].imag()/pow(2,fft_scale) << endl;
		}
		return y;
	}
	else{
		vector<HE_CKKS::scalar_t> y(degree/2);
		vector<HE_CKKS::complex_t> complex_y(degree/2);
		complex_y = this->fft(x, degree, false);
		// puts("image");
		// cout << "fft ok" << endl;
		for(int i =0; i < degree/2; i++){
			y[i] = complex_y[matrix_reps_index_map_[i]].real();
			// y[i] = complex_y[i].real();
			// cout<< complex_y[i].imag()/pow(2,fft_scale) << endl;
		}
		return y;
	}
}

// 本地encode(不含ntt，因为ifft->ntt中间需要一次模数转换)，不改变输入的位宽与scale，输入需已经是定点数表示，size是N/2个元素，输出是多项式度数N个复数
vector<HE_CKKS::scalar_t> HE_CKKS::ckks_encode(vector<HE_CKKS::scalar_t> x, int slot, bool half){
	int degree = slot * 2;
    vector<HE_CKKS::scalar_t> y(degree);
    vector<HE_CKKS::complex_t> complex_x(degree);
	vector<HE_CKKS::complex_t> complex_y(degree);
    for (std::size_t i = 0; i < slot; i++){
		complex_x[matrix_reps_index_map_[i]] = HE_CKKS::complex_t(x[i], 0);
		// TODO: if values are real, the following values should be set to zero, and multiply results by 2.
		complex_x[matrix_reps_index_map_[i + slot]] = std::conj(HE_CKKS::complex_t(x[i], 0));
	}
	// cout<<"print complex_x"<<endl;
	// for(int i = 0; i < size*2; i++){
	// 	cout << complex_x[i].real()/pow(2,10) << " " << complex_x[i].imag()/pow(2,10) << endl;
	// }
	// cout << "before ifft" << endl;
    complex_y = this->ifft(complex_x, degree, false);
	// cout << "end ifft" << endl;
    // puts("image");
    for(int i =0; i < degree; i++){
        y[i] = complex_y[i].real();
        // cout<< complex_y[i].imag()/pow(2,fft_scale) << endl;
    }
	    return y;
	}

vector<HE_CKKS::scalar_t> HE_CKKS::ckks_encode_long_double(vector<HE_CKKS::scalar_t> x, int slot, bool half){
	int degree = slot * 2;
	vector<HE_CKKS::scalar_t> y(degree);
	vector<HE_CKKS::complex_t> complex_x(degree);
	for (std::size_t i = 0; i < slot; i++){
		complex_x[matrix_reps_index_map_[i]] = HE_CKKS::complex_t(x[i], 0);
		complex_x[matrix_reps_index_map_[i + slot]] = std::conj(HE_CKKS::complex_t(x[i], 0));
	}
	vector<HE_CKKS::complex_t> complex_y = this->ifft_long_double(std::move(complex_x), degree);
	for(int i =0; i < degree; i++){
		y[i] = complex_y[i].real();
	}
	return y;
}

vector<HE_CKKS::scalar_t> HE_CKKS::ckks_encode_int(vector<HE_CKKS::scalar_t> x, int slot, int l_FFT, bool half){
	int degree = slot * 2;
    vector<HE_CKKS::scalar_t> y(degree);
    vector<HE_CKKS::complex_t> complex_x(degree);
	for (std::size_t i = 0; i < slot; i++){
		complex_x[matrix_reps_index_map_[i]] = HE_CKKS::complex_t(x[i], 0);
		complex_x[matrix_reps_index_map_[i + slot]] = std::conj(HE_CKKS::complex_t(x[i], 0));
	}
    vector<HE_CKKS::complex_t> complex_y = this->ifft_int(std::move(complex_x), degree, l_FFT);
    const uint64_t mask = (l_FFT == 64) ? ~uint64_t{0}
                                        : ((uint64_t{1} << l_FFT) - 1ULL);
    for(int i = 0; i < degree; i++){
        y[i] = complex_y[i].real() & mask;
    }
	    return y;
	}

// 本地定点数ntt，size是poly degree，输入输出均mod Q，输入范围是[-Q/2,Q/2],输出[0,Q]且构建了RNS。认为输入输出scale相同
void HE_CKKS::ckks_ntt(vector<HE_CKKS::scalar_t> x, int size,double scale, Plaintext &destination){
	// Next, conduct NTT in RNS.
	auto context_data_ptr = context->get_context_data(context->first_parms_id());
	auto &context_data = *context_data_ptr;
	auto &parms = context_data.parms();
	auto &coeff_modulus = parms.coeff_modulus();
	std::size_t coeff_modulus_size = coeff_modulus.size();
	std::size_t coeff_count = parms.poly_modulus_degree();
	auto ntt_tables = context_data.small_ntt_tables();
	MemoryPoolHandle pool = MemoryManager::GetPool();
	// Compute max(|x[i]|) using purely integer arithmetic so that we keep
	// full 64-bit precision for shares whose magnitude exceeds 2^53.  The
	// previous implementation routed through std::fabs on an int64_t, which
	// silently promoted to double and dropped the bottom bits for large
	// CRT-style coefficients (Q ~ 2^60), corrupting the round-trip.
	uint64_t max_abs = 0;
	for (std::size_t i = 0; i < coeff_count; i++)
	{
		int64_t coeffd_i = static_cast<int64_t>(x[i]);
		uint64_t abs_i;
		if (coeffd_i == std::numeric_limits<int64_t>::min())
			abs_i = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
		else if (coeffd_i < 0)
			abs_i = static_cast<uint64_t>(-coeffd_i);
		else
			abs_i = static_cast<uint64_t>(coeffd_i);
		if (abs_i > max_abs) max_abs = abs_i;
	}

	int max_coeff_bit_count = (max_abs == 0)
		? 1
		: static_cast<int>(util::get_significant_bit_count(max_abs));
	// cout << "max_coeff_bit_count = " << max_coeff_bit_count << endl;
	// cout << "total_coeff_modulus_bit_count = " << context_data.total_coeff_modulus_bit_count() << endl;
	if (max_coeff_bit_count > context_data.total_coeff_modulus_bit_count())
	{
		throw std::invalid_argument("encoded values are too large");
	}

	double two_pow_64 = std::pow(2.0, 64);

	// Resize destination to appropriate size
	// Need to first set parms_id to zero, otherwise resize
	// will throw an exception.
	destination.parms_id() = parms_id_zero;
	destination.resize(seal::util::mul_safe(coeff_count, coeff_modulus_size));
	// for (std::size_t j = 0; j < coeff_modulus_size; j++)
	// {
	// 	std::cout<< "coeff_modulus["<<j<<"] = " << coeff_modulus[j].value() <<std::endl;
	// }
	// Use faster decomposition methods(RNS) when possible
	if (max_coeff_bit_count <= 64)
	{
		for (std::size_t i = 0; i < coeff_count; i++)
		{
			int64_t coeffd = static_cast<int64_t>(x[i]);
			bool is_negative = (coeffd < 0);
			std::uint64_t coeffu;
			if (coeffd == std::numeric_limits<int64_t>::min())
				coeffu = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
			else
				coeffu = static_cast<std::uint64_t>(is_negative ? -coeffd : coeffd);

			if (is_negative)
			{
				for (std::size_t j = 0; j < coeff_modulus_size; j++)
				{
					destination[i + (j * coeff_count)] = util::negate_uint_mod(
						util::barrett_reduce_64(coeffu, coeff_modulus[j]), coeff_modulus[j]);
				}
			}
			else
			{
				for (std::size_t j = 0; j < coeff_modulus_size; j++)
				{
					destination[i + (j * coeff_count)] = util::barrett_reduce_64(coeffu, coeff_modulus[j]);
				}
			}
		}
	}
	else if (max_coeff_bit_count <= 128)
	{
		for (std::size_t i = 0; i < coeff_count; i++)
		{
			int64_t coeffd = (int64_t)x[i];
			bool is_negative = std::signbit(coeffd);
			coeffd = std::fabs(coeffd);

			std::uint64_t coeffu[2]{ static_cast<std::uint64_t>(std::fmod(coeffd, two_pow_64)),
										static_cast<std::uint64_t>(coeffd / two_pow_64) };

			if (is_negative)
			{
				for (std::size_t j = 0; j < coeff_modulus_size; j++)
				{
					destination[i + (j * coeff_count)] = util::negate_uint_mod(
						util::barrett_reduce_128(coeffu, coeff_modulus[j]), coeff_modulus[j]);
				}
			}
			else
			{
				for (std::size_t j = 0; j < coeff_modulus_size; j++)
				{
					destination[i + (j * coeff_count)] = util::barrett_reduce_128(coeffu, coeff_modulus[j]);
				}
			}
		}
	}
	else
	{
		// Slow case
		auto coeffu(util::allocate_uint(coeff_modulus_size, pool));
		for (std::size_t i = 0; i < coeff_modulus_size; i++)
		{
			int64_t coeffd = (int64_t)x[i];
			bool is_negative = std::signbit(coeffd);
			coeffd = std::fabs(coeffd);

			// We are at this point guaranteed to fit in the allocated space
			util::set_zero_uint(coeff_modulus_size, coeffu.get());
			auto coeffu_ptr = coeffu.get();
			while (coeffd >= 1)
			{
				*coeffu_ptr++ = static_cast<std::uint64_t>(std::fmod(coeffd, two_pow_64));
				coeffd /= two_pow_64;
			}

			// Next decompose this coefficient
			context_data.rns_tool()->base_q()->decompose(coeffu.get(), pool);

			// Finally replace the sign if necessary
			if (is_negative)
			{
				for (std::size_t j = 0; j < coeff_modulus_size; j++)
				{
					destination[i + (j * coeff_count)] = util::negate_uint_mod(coeffu[j], coeff_modulus[j]);
				}
			}
			else
			{
				for (std::size_t j = 0; j < coeff_modulus_size; j++)
				{
					destination[i + (j * coeff_count)] = coeffu[j];
				}
			}
		}
	}
	// std::vector<uint64_t> my_destination;
	// for(int i=0;i<destination.coeff_count();i++){
	// 	my_destination.push_back(destination[i]);
	// }
	// write_to_file<std::vector<uint64_t>>("/ezpc_dir/EzPC/SCI/tests/bert_bolt/output/destination.txt",my_destination);
	// my_destination = read_from_file2<uint64_t>("/ezpc_dir/EzPC/SCI/tests/bert_bolt/output/destination_seal.txt");
	// for(int i=0;i<destination.coeff_count();i++){
	// 	destination[i] = my_destination[i];
	// }
	// Transform to NTT domain
	for (std::size_t i = 0; i < coeff_modulus_size; i++)
	{
		seal::util::ntt_negacyclic_harvey(destination.data(i * coeff_count), ntt_tables[i]);
	}
	destination.parms_id() = context->first_parms_id();
	destination.scale() = scale;
	return;
}

void HE_CKKS::ckks_ntt_crt(
	const vector<vector<HE_CKKS::scalar_t>> &residues,
	int size,
	double scale,
	Plaintext &destination) {
	auto context_data_ptr = context->get_context_data(context->first_parms_id());
	auto &context_data = *context_data_ptr;
	auto &parms = context_data.parms();
	auto &coeff_modulus = parms.coeff_modulus();
	std::size_t coeff_modulus_size = coeff_modulus.size();
	std::size_t coeff_count = parms.poly_modulus_degree();
	auto ntt_tables = context_data.small_ntt_tables();

	if ((std::size_t)size != coeff_count) {
		throw std::invalid_argument("ckks_ntt_crt: degree mismatch");
	}
	if (residues.size() != coeff_modulus_size) {
		throw std::invalid_argument("ckks_ntt_crt: CRT limb count mismatch");
	}
	for (std::size_t j = 0; j < coeff_modulus_size; j++) {
		if (residues[j].size() != coeff_count) {
			throw std::invalid_argument("ckks_ntt_crt: residue vector size mismatch");
		}
	}

	destination.parms_id() = parms_id_zero;
	destination.resize(seal::util::mul_safe(coeff_count, coeff_modulus_size));
	for (std::size_t j = 0; j < coeff_modulus_size; j++) {
		for (std::size_t i = 0; i < coeff_count; i++) {
			destination[i + (j * coeff_count)] =
				seal::util::barrett_reduce_64(residues[j][i], coeff_modulus[j]);
		}
		seal::util::ntt_negacyclic_harvey(
			destination.data(j * coeff_count), ntt_tables[j]);
	}
	destination.parms_id() = context->first_parms_id();
	destination.scale() = scale;
	return;
}

// 本地intt，输入输出均mod Q，输入是Plaintext, 范围是[0,Q],输出[-Q/2,Q/2]。暂不考虑scale。
vector<std::complex<HE_CKKS::scalar_t>> HE_CKKS::ckks_intt(Plaintext &plain){
	auto context_data_ptr = context->get_context_data(plain.parms_id());
	auto &context_data = *context_data_ptr;
	auto &parms = context_data.parms();
	std::size_t coeff_modulus_size = parms.coeff_modulus().size();
	std::size_t coeff_count = parms.poly_modulus_degree();
	std::size_t rns_poly_uint64_count = util::mul_safe(coeff_count, coeff_modulus_size);
	auto ntt_tables = context_data.small_ntt_tables();
	auto decryption_modulus = context_data.total_coeff_modulus();
	auto upper_half_threshold = context_data.upper_half_threshold();
	int logn = util::get_power_of_two(coeff_count);
	// Create mutable copy of input
	MemoryPoolHandle pool = MemoryManager::GetPool();
	auto plain_copy(util::allocate_uint(rns_poly_uint64_count, pool));
	util::set_uint(plain.data(), rns_poly_uint64_count, plain_copy.get());
	// cout << "coeff_modulus_size:" << coeff_modulus_size << endl;
	// Transform each polynomial from NTT domain
	for (std::size_t i = 0; i < coeff_modulus_size; i++)
	{
		util::inverse_ntt_negacyclic_harvey(plain_copy.get() + (i * coeff_count), ntt_tables[i]);
	}
	// cout << "OK" << endl;
	// CRT-compose the polynomial
	context_data.rns_tool()->base_q()->compose_array(plain_copy.get(), coeff_count, pool);

	std::vector<std::complex<scalar_t>> res(coeff_count, 0);

	// Return the polynomial coefficient verbatim in [0, Q), preserving full
	// 64-bit precision.  This matches the contract expected by the downstream
	// `field_to_ring` protocol (Appendix C.3 of the BLB paper), which treats
	// the input as an additive share over Z_Q and runs `z_prime2ring` to
	// recover the centred representative modulo 2^l.  The previous
	// implementation accumulated CRT limbs through `double`, silently
	// dropping ~7 bits of precision once a limb exceeded 2^53 and corrupting
	// every Q that approached 2^60.  Multi-prime Q (>64 bits) is not
	// supported by this conversion path; the caller must keep
	// `coeff_modulus_size == 1` for MPC<->HE exchange.
	for (std::size_t i = 0; i < coeff_count; i++)
	{
		const uint64_t *coeff_ptr = plain_copy.get() + i * coeff_modulus_size;
		res[i] = std::complex<scalar_t>(coeff_ptr[0], static_cast<scalar_t>(0));
	}
	return res;
}

//输入的x已经是定点数表示
vector<HE_CKKS::complex_t> HE_CKKS::fft(vector<HE_CKKS::complex_t> x, int degree, bool use_matrix_mul){
    int slot = degree/2;
    if(degree<=1){
        return x;
    }
    vector<HE_CKKS::complex_t> y(degree);
	using ST = typename std::make_signed<scalar_t>::type;
	if (use_matrix_mul){
		#pragma omp parallel for
		for(int r=0; r<slot; ++r){
			y[r] = HE_CKKS::complex_t(0, 0);
			for (size_t c = 0; c < degree; ++c) {
				y[r] += decode_mat_[r * degree + c] * x[c];
			}
			scalar_t real_dest = static_cast<scalar_t>(static_cast<ST>(y[r].real()) >> (this->fft_scale));
			scalar_t imag_dest = static_cast<scalar_t>(static_cast<ST>(y[r].imag()) >> (this->fft_scale));
			y[r] = HE_CKKS::complex_t(real_dest, imag_dest);
		}
        return y;
	}
    // Default path: complex<double> DWT with no per-butterfly truncation.
    // We treat the uint64 real/imag parts as signed int64 (two's complement)
    // when converting to double, so a "negative share" (high bit set) maps to
    // the correct negative real value.  This is required for FFT linearity
    // over the integers: fft(s_a)+fft(s_b)=fft(s_a+s_b) holds exactly in
    // double arithmetic up to 1ULP per stage, instead of the ~2^l/sqrt(N)
    // error caused by per-butterfly integer truncation.
    int N = degree;
    vector<complex_double> x_d(N);
    for (int i = 0; i < N; i++) {
        int64_t re_i = static_cast<int64_t>(x[i].real());
        int64_t im_i = static_cast<int64_t>(x[i].imag());
        x_d[i] = complex_double(static_cast<double>(re_i), static_cast<double>(im_i));
    }
    fft_handler_double_.transform_to_rev(
        x_d.data(),
        seal::util::get_power_of_two(N),
        root_powers_2n.data());
    const double max_int64 = 9.2233720368547748e18;
    const double min_int64 = -9.2233720368547758e18;
    for (int i = 0; i < N; i++) {
        double re = std::round(x_d[i].real());
        double im = std::round(x_d[i].imag());
        if (re > max_int64) re = max_int64;
        if (re < min_int64) re = min_int64;
        if (im > max_int64) im = max_int64;
        if (im < min_int64) im = min_int64;
        y[i] = HE_CKKS::complex_t(
            static_cast<scalar_t>(static_cast<int64_t>(re)),
            static_cast<scalar_t>(static_cast<int64_t>(im)));
    }
    return y;
}

vector<HE_CKKS::complex_t> HE_CKKS::ifft(vector<HE_CKKS::complex_t> x, int degree, bool use_matrix_mul){
    size_t logn = std::log2(degree);
	int slot = degree/2;
    if(degree<=1){
        return x;
    }
    vector<HE_CKKS::complex_t> y(degree, HE_CKKS::complex_t(0U, 0U));
	if(use_matrix_mul){
		using ST = typename std::make_signed<scalar_t>::type;
		#pragma omp parallel for 
		for (size_t r = 0; r < degree; r++) {
			scalar_t tmp = 0;
			for (size_t c = 0; c < slot; c++) {
				tmp += 2 * encode_mat_[r * slot + c].real() * x[c].real();
				tmp += 2 * encode_mat_[r * slot + c].imag() * x[c].imag();
			}
			y[r] = static_cast<scalar_t>(static_cast<ST>(tmp) >> (this->fft_scale + logn));
		}
        return y;
	}
    // Default path: complex<double> DWT with no per-butterfly truncation.
    // The 1/N normalization is folded into the final iteration via the
    // ``scalar`` argument (matches SEAL's CKKSEncoder).
    int N = degree;
    vector<complex_double> x_d(N);
    for (int i = 0; i < N; i++) {
        int64_t re_i = static_cast<int64_t>(x[i].real());
        int64_t im_i = static_cast<int64_t>(x[i].imag());
        x_d[i] = complex_double(static_cast<double>(re_i), static_cast<double>(im_i));
    }
    double inv_n = 1.0 / static_cast<double>(N);
    fft_handler_double_.transform_from_rev(
        x_d.data(),
        seal::util::get_power_of_two(N),
        inv_root_powers_2n.data(),
        &inv_n);
    const double max_int64 = 9.2233720368547748e18;
    const double min_int64 = -9.2233720368547758e18;
    for (int i = 0; i < N; i++) {
        double re = std::round(x_d[i].real());
        double im = std::round(x_d[i].imag());
        if (re > max_int64) re = max_int64;
        if (re < min_int64) re = min_int64;
        if (im > max_int64) im = max_int64;
        if (im < min_int64) im = min_int64;
        y[i] = HE_CKKS::complex_t(
            static_cast<scalar_t>(static_cast<int64_t>(re)),
            static_cast<scalar_t>(static_cast<int64_t>(im)));
    }
	    return y;
	}

namespace {
uint64_t blb_pack_long_double_to_u64(long double v) {
	const long double max_i64 =
		(long double)std::numeric_limits<int64_t>::max();
	const long double min_i64 =
		(long double)std::numeric_limits<int64_t>::min();
	long double r = std::round(v);
	if (r > max_i64) r = max_i64;
	if (r < min_i64) r = min_i64;
	return (uint64_t)(int64_t)r;
}
}

vector<HE_CKKS::complex_t> HE_CKKS::fft_long_double(vector<HE_CKKS::complex_t> x, int degree) {
	int N = degree;
	if (N <= 1) return x;
	int log_n = (int)std::log2((double)N);
	assert(((size_t)N == ((size_t)1 << log_n)) &&
	       "fft_long_double: degree must be a power of two");

	auto to_ld = [](uint64_t v) -> long double {
		return (long double)(int64_t)v;
	};
	auto pack = [](HE_CKKS::complex_long_double v) -> HE_CKKS::complex_t {
		return HE_CKKS::complex_t(
			blb_pack_long_double_to_u64(v.real()),
			blb_pack_long_double_to_u64(v.imag()));
	};

	vector<complex_long_double> values(N);
	for (int i = 0; i < N; i++) {
		values[i] = complex_long_double(to_ld(x[i].real()), to_ld(x[i].imag()));
	}

	size_t roots_idx = 0;
	size_t gap = (size_t)N >> 1;
	size_t m = 1;
	auto butterfly = [&](size_t xi, size_t yi, complex_long_double rt) {
		complex_long_double u = values[xi];
		complex_long_double v = values[yi] * rt;
		values[xi] = u + v;
		values[yi] = u - v;
	};
	for (; m < (size_t)(N >> 1); m <<= 1) {
		size_t offset = 0;
		for (size_t i = 0; i < m; i++) {
			++roots_idx;
			const auto &rp = this->root_powers_2n[roots_idx];
			complex_long_double rt((long double)rp.real(), (long double)rp.imag());
			for (size_t j = 0; j < gap; j++) {
				butterfly(offset + j, offset + j + gap, rt);
			}
			offset += gap << 1;
		}
		gap >>= 1;
	}
	for (size_t i = 0; i < m; i++) {
		++roots_idx;
		const auto &rp = this->root_powers_2n[roots_idx];
		complex_long_double rt((long double)rp.real(), (long double)rp.imag());
		butterfly(2 * i, 2 * i + 1, rt);
	}

	vector<complex_t> y(N);
	for (int i = 0; i < N; i++) y[i] = pack(values[i]);
	return y;
}

vector<HE_CKKS::complex_t> HE_CKKS::ifft_long_double(vector<HE_CKKS::complex_t> x, int degree) {
	if (degree <= 1) return x;
	int N = degree;
	int log_n = (int)std::log2((double)N);
	assert(((size_t)N == ((size_t)1 << log_n)) &&
	       "ifft_long_double: degree must be a power of two");

	auto to_ld = [](uint64_t v) -> long double {
		return (long double)(int64_t)v;
	};
	auto pack = [](HE_CKKS::complex_long_double v) -> HE_CKKS::complex_t {
		return HE_CKKS::complex_t(
			blb_pack_long_double_to_u64(v.real()),
			blb_pack_long_double_to_u64(v.imag()));
	};

	vector<complex_long_double> values(N);
	for (int i = 0; i < N; i++) {
		values[i] = complex_long_double(to_ld(x[i].real()), to_ld(x[i].imag()));
	}

	size_t gap = 1;
	for (size_t m = (size_t)N >> 1; m >= 1; m >>= 1) {
		size_t offset = 0;
		size_t roots_idx = m;
		for (size_t i = 0; i < m; i++, roots_idx++) {
			const auto &rp = this->inv_root_powers_2n[roots_idx];
			complex_long_double rt((long double)rp.real(), (long double)rp.imag());
			for (size_t j = 0; j < gap; j++) {
				size_t xi = offset + j;
				size_t yi = xi + gap;
				complex_long_double a = values[xi];
				complex_long_double b = values[yi];
				complex_long_double sum = a + b;
				complex_long_double diff = (a - b) * rt;
				values[xi] = sum * (long double)0.5;
				values[yi] = diff * (long double)0.5;
			}
			offset += gap << 1;
		}
		if (m == 1) break;
		gap <<= 1;
	}

	vector<complex_t> y(N);
	for (int i = 0; i < N; i++) y[i] = pack(values[i]);
	return y;
}

vector<HE_CKKS::complex_t> HE_CKKS::ifft_int(vector<HE_CKKS::complex_t> x, int degree, int l_FFT) {
    if (degree <= 1) return x;
    int N = degree;
    int log_n = (int)std::log2((double)N);
    assert(((size_t)N == ((size_t)1 << log_n)) && "ifft_int: degree must be a power of two");
    assert(l_FFT >= 1 && l_FFT <= 64 && "ifft_int: l_FFT must be in [1, 64]");
    assert(this->fft_scale >= 1 && this->fft_scale <= 30 && "ifft_int: fft_scale must be in [1, 30]");

    const int FS = this->fft_scale;
    const uint64_t mod_mask = (l_FFT == 64) ? ~uint64_t{0}
                                            : ((1ULL << l_FFT) - 1ULL);
    const __int128 sign_bit = (__int128)1 << (l_FFT - 1);
    const __int128 sign_ext_mask = (l_FFT == 64) ? (__int128)0
                                                 : ~(((__int128)1 << l_FFT) - 1);

    auto sign_ext = [&](uint64_t v) -> __int128 {
        if (l_FFT == 64) {
            return (__int128)(int64_t)v;
        }
        __int128 vv = (__int128)(v & mod_mask);
        if (vv & sign_bit) vv |= sign_ext_mask;
        return vv;
    };

    auto pack = [&](__int128 v) -> uint64_t {
        return (uint64_t)((unsigned __int128)v) & mod_mask;
    };

    auto inv_root_int = [&](size_t i) -> std::pair<__int128, __int128> {
        const auto &rp = this->inv_root_powers_2n[i];
        double scale = std::ldexp(1.0, FS);
        int64_t re = (int64_t)std::llround(rp.real() * scale);
        int64_t im = (int64_t)std::llround(rp.imag() * scale);
        return { (__int128)re, (__int128)im };
    };

    auto trunc = [&](__int128 v) -> __int128 {
        return v >> FS;
    };
    auto half = [](__int128 v) -> __int128 {
        return v >> 1;
    };

    vector<complex_t> values = std::move(x);

    size_t gap = 1;
    for (size_t m = (size_t)N >> 1; m >= 1; m >>= 1) {
        size_t offset = 0;
        size_t roots_idx = m;
        for (size_t i = 0; i < m; i++, roots_idx++) {
            auto rt = inv_root_int(roots_idx);
            __int128 rr = rt.first, ri = rt.second;
            for (size_t j = 0; j < gap; j++) {
                size_t xi = offset + j;
                size_t yi = xi + gap;
                __int128 a_re = sign_ext(values[xi].real());
                __int128 a_im = sign_ext(values[xi].imag());
                __int128 b_re = sign_ext(values[yi].real());
                __int128 b_im = sign_ext(values[yi].imag());

                __int128 sum_re = a_re + b_re;
                __int128 sum_im = a_im + b_im;
                __int128 diff_re = a_re - b_re;
                __int128 diff_im = a_im - b_im;
                __int128 v_re = trunc(diff_re * rr - diff_im * ri);
                __int128 v_im = trunc(diff_re * ri + diff_im * rr);

                values[xi] = complex_t(pack(half(sum_re)), pack(half(sum_im)));
                values[yi] = complex_t(pack(half(v_re)), pack(half(v_im)));
            }
            offset += gap << 1;
        }
        if (m == 1) break;
        gap <<= 1;
    }
    return values;
}

// ----------------------------------------------------------------------
// BLB §C.4 integer FFT with per-stage probabilistic truncation.
//
// The structure mirrors SEAL's DWTHandler::transform_to_rev (decimation-
// in-frequency / Gentleman-Sande) so the output FFT-bin layout matches
// the default complex<double> path; in particular, ckks_decode_int can
// project the result onto slots via matrix_reps_index_map_ exactly as
// ckks_decode does.
//
// Per-butterfly arithmetic, with twiddle r at fixed-point scale 2^fft_scale:
//   __int128 v = ((__int128) y_share * r) >> fft_scale;       (4 mults, 1 add, 1 sub)
//   x_share' = (x_share + v) mod 2^l_FFT;
//   y_share' = (x_share - v) mod 2^l_FFT;
// Each MPC party runs this on its own additive share independently.
// The right-shift after every twiddle multiply is the SecureML/Wagh
// non-interactive probabilistic truncation; it introduces at most ±1
// LSB error (per coordinate, per butterfly) when the combined share-sum
// is bounded well below 2^l_FFT (which is the +40 buffer's job).
//
// Twiddle conversion: we rebuild integer twiddles on the fly from the
// double-precision unit-circle table ``root_powers_2n'' rather than the
// pre-existing ``root_powers_2n_scaled'' array, because the latter is
// initialized via an unsigned-cast of a possibly-negative double which
// is implementation-defined (and on x86 produces 0 for negative inputs
// in many configurations).  llround on int64 is well-defined.
// ----------------------------------------------------------------------
vector<HE_CKKS::complex_t> HE_CKKS::fft_int(vector<HE_CKKS::complex_t> x, int degree, int l_FFT) {
    int N = degree;
    if (N <= 1) return x;
    int log_n = (int)std::log2((double)N);
    assert(((size_t)N == ((size_t)1 << log_n)) && "fft_int: degree must be a power of two");
    assert(l_FFT >= 1 && l_FFT <= 64 && "fft_int: l_FFT must be in [1, 64]");
    assert(this->fft_scale >= 1 && this->fft_scale <= 30 && "fft_int: fft_scale must be in [1, 30]");

    const int FS = this->fft_scale;
    const uint64_t mod_mask = (l_FFT == 64) ? ~uint64_t{0}
                                            : ((1ULL << l_FFT) - 1ULL);
    const __int128 sign_bit = (__int128)1 << (l_FFT - 1);
    const __int128 sign_ext_mask = (l_FFT == 64) ? (__int128)0
                                                 : ~(((__int128)1 << l_FFT) - 1);

	auto sign_ext = [&](uint64_t v) -> __int128 {
	    if (l_FFT == 64) {
	        return (__int128)(int64_t)v;  // high bit IS sign
	    }
        __int128 vv = (__int128)(v & mod_mask);
        if (vv & sign_bit) {
            vv |= sign_ext_mask;
	    }
	    return vv;
	};
    // Decode-side FFT only: MPC->CKKS IFFT must keep signed shares, while
    // CKKS->MPC FFT can A/B unsigned share lifting to avoid wrap outliers.
	const bool unsigned_share_trunc =
	    []() {
	        const char *env = std::getenv("BLB_INT_FFT_UNSIGNED_SHARES");
	        return env && env[0] && env[0] != '0';
	    }();
	auto lift_share = [&](uint64_t v) -> __int128 {
	    if (!unsigned_share_trunc) return sign_ext(v);
	    return (__int128)(v & mod_mask);
	};

    auto pack = [&](__int128 v) -> uint64_t {
        return (uint64_t)((unsigned __int128)v) & mod_mask;
    };

    // Compute integer twiddles on the fly from the unit-circle double table.
    auto root_int = [&](size_t i) -> std::pair<__int128, __int128> {
        const auto &rp = this->root_powers_2n[i];
        double scale = std::ldexp(1.0, FS);
        int64_t re = (int64_t)std::llround(rp.real() * scale);
        int64_t im = (int64_t)std::llround(rp.imag() * scale);
        return { (__int128)re, (__int128)im };
    };

    // Arithmetic right-shift on signed __int128 (GCC).
    auto trunc = [&](__int128 v) -> __int128 {
        return v >> FS;
    };

    vector<complex_t> values = std::move(x);

    size_t roots_idx = 0;
    size_t gap = (size_t)N >> 1;
    size_t m = 1;

    auto butterfly = [&](size_t xi, size_t yi, __int128 rr, __int128 ri) {
	    __int128 ur_re = lift_share(values[xi].real());
	    __int128 ur_im = lift_share(values[xi].imag());
	    __int128 yr_re = lift_share(values[yi].real());
	    __int128 yr_im = lift_share(values[yi].imag());
        __int128 v_re_full = yr_re * rr - yr_im * ri;
        __int128 v_im_full = yr_re * ri + yr_im * rr;
        __int128 v_re = trunc(v_re_full);
        __int128 v_im = trunc(v_im_full);
        __int128 nx_re = ur_re + v_re;
        __int128 nx_im = ur_im + v_im;
        __int128 ny_re = ur_re - v_re;
        __int128 ny_im = ur_im - v_im;
        values[xi] = complex_t(pack(nx_re), pack(nx_im));
        values[yi] = complex_t(pack(ny_re), pack(ny_im));
    };

    for (; m < (size_t)(N >> 1); m <<= 1) {
        size_t offset = 0;
        for (size_t i = 0; i < m; i++) {
            ++roots_idx;
            auto rt = root_int(roots_idx);
            __int128 rr = rt.first, ri = rt.second;
            for (size_t j = 0; j < gap; j++) {
                butterfly(offset + j, offset + j + gap, rr, ri);
            }
            offset += gap << 1;
        }
        gap >>= 1;
    }
    for (size_t i = 0; i < m; i++) {
        ++roots_idx;
        auto rt = root_int(roots_idx);
        __int128 rr = rt.first, ri = rt.second;
        butterfly(2 * i, 2 * i + 1, rr, ri);
    }
    return values;
}

vector<HE_CKKS::scalar_t> HE_CKKS::ckks_decode_int(vector<HE_CKKS::complex_t> x,
                                                  int degree, int l_FFT, bool half) {
    vector<complex_t> complex_y = this->fft_int(std::move(x), degree, l_FFT);
    if (half) {
        vector<scalar_t> y(degree);
        for (int i = 0; i < degree / 2; i++) {
            y[i]               = complex_y[matrix_reps_index_map_[i]].real();
            y[i + degree / 2]  = complex_y[matrix_reps_index_map_[i]].imag();
        }
        return y;
    }
    vector<scalar_t> y(degree / 2);
    for (int i = 0; i < degree / 2; i++) {
        y[i] = complex_y[matrix_reps_index_map_[i]].real();
    }
    return y;
}

vector<HE_CKKS::scalar_t> HE_CKKS::ckks_decode_long_double(vector<HE_CKKS::complex_t> x,
                                                           int degree, bool half) {
    vector<complex_t> complex_y = this->fft_long_double(std::move(x), degree);
    if (half) {
        vector<scalar_t> y(degree);
        for (int i = 0; i < degree / 2; i++) {
            y[i]              = complex_y[matrix_reps_index_map_[i]].real();
            y[i + degree / 2] = complex_y[matrix_reps_index_map_[i]].imag();
        }
        return y;
    }
    vector<scalar_t> y(degree / 2);
    for (int i = 0; i < degree / 2; i++) {
        y[i] = complex_y[matrix_reps_index_map_[i]].real();
    }
    return y;
}
