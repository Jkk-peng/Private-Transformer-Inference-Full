#include <seal/seal.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace seal;


// mkdir -p build
// cd build
// cmake .. -DCMAKE_PREFIX_PATH=/usr/local
// cmake --build . -j


struct Config
{
    size_t poly_modulus_degree = 16384;
    vector<int> coeff_modulus_bits{60, 40, 40, 40, 40, 60};
    vector<int> scale_bits_list{14,16,18,20,22,24,26,28,30,32,34,36};
    int fresh_reps = 200;
    int sim_reps_encode = 200;
    int sim_reps_fresh = 200;
    double alpha = 1e-3;
    double sigma = 3.2;
    int h = -1;
    int active_slots = 4096;
    uint64_t seed = 20260324;
    string out_dir = "../ckks_message_sim_compare_out";
    int gmm_em_iters = 80;
};

struct TheoryReal
{
    double std_real = numeric_limits<double>::quiet_NaN();
    double inf_real = numeric_limits<double>::quiet_NaN();
};

struct ZeroMeanGMM2
{
    double weight_core = numeric_limits<double>::quiet_NaN();
    double sigma_core = numeric_limits<double>::quiet_NaN();
    double sigma_tail = numeric_limits<double>::quiet_NaN();
};

struct SlotStats
{
    double mu = 0.0;
    double std = 0.0;
    double skew = numeric_limits<double>::quiet_NaN();
    double excess_kurtosis = numeric_limits<double>::quiet_NaN();
};

static double inv_norm_cdf(double p)
{
    if (p <= 0.0 || p >= 1.0)
    {
        throw invalid_argument("inv_norm_cdf input p must be in (0,1)");
    }

    static const double a1 = -3.969683028665376e+01;
    static const double a2 =  2.209460984245205e+02;
    static const double a3 = -2.759285104469687e+02;
    static const double a4 =  1.383577518672690e+02;
    static const double a5 = -3.066479806614716e+01;
    static const double a6 =  2.506628277459239e+00;

    static const double b1 = -5.447609879822406e+01;
    static const double b2 =  1.615858368580409e+02;
    static const double b3 = -1.556989798598866e+02;
    static const double b4 =  6.680131188771972e+01;
    static const double b5 = -1.328068155288572e+01;

    static const double c1 = -7.784894002430293e-03;
    static const double c2 = -3.223964580411365e-01;
    static const double c3 = -2.400758277161838e+00;
    static const double c4 = -2.549732539343734e+00;
    static const double c5 =  4.374664141464968e+00;
    static const double c6 =  2.938163982698783e+00;

    static const double d1 =  7.784695709041462e-03;
    static const double d2 =  3.224671290700398e-01;
    static const double d3 =  2.445134137142996e+00;
    static const double d4 =  3.754408661907416e+00;

    const double plow = 0.02425;
    const double phigh = 1.0 - plow;

    double q, r;
    if (p < plow)
    {
        q = std::sqrt(-2.0 * std::log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    else if (p <= phigh)
    {
        q = p - 0.5;
        r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    else
    {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
                ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
}

static double erfinv_from_norm(double x)
{
    return inv_norm_cdf((x + 1.0) * 0.5) / std::sqrt(2.0);
}

static double H_R_real(double alpha, size_t N)
{
    double p = std::pow(1.0 - alpha, 2.0 / static_cast<double>(N));
    return erfinv_from_norm(p);
}

static TheoryReal theory_encode_real(size_t N, double alpha, int scale_bits)
{
    double rho = 1.0 / std::sqrt(12.0);
    double Delta = std::pow(2.0, scale_bits);
    double H = H_R_real(alpha, N);
    // Empirical calibration: SEAL's actual encode-noise std is ~sqrt(2)x larger than
    // the iid U(-1/2,1/2) coefficient model predicts.
    const double encode_calib = std::sqrt(2.0);

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho * encode_calib / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho * encode_calib / Delta;
    return t;
}

static TheoryReal theory_fresh_real(size_t N, double alpha, double sigma, int h, int scale_bits)
{
    // SEAL encryption randomness u is ternary uniform on {-1,0,1}, so its
    // L2-variance contribution is 2N/3 (NOT N/2 as in the sparse-ternary HEAAN model).
    double rho = std::sqrt(2.0 * static_cast<double>(N) / 3.0 + static_cast<double>(h) + 1.0) * sigma;
    double Delta = std::pow(2.0, scale_bits);
    double H = H_R_real(alpha, N);

    TheoryReal t;
    t.std_real = std::sqrt(static_cast<double>(N) / 2.0) * rho / Delta;
    t.inf_real = std::sqrt(static_cast<double>(N)) * H * rho / Delta;
    return t;
}

static vector<double> fixed_real_slots(size_t slots)
{
    const vector<double> base = {
        0.0, 0.125, -0.125, 0.5, -0.5, 1.0, -1.0, 2.0,
        -2.0, 4.0, -4.0, 0.03125, -0.03125, 0.75, -0.75, 3.141592653589793,
        -3.141592653589793, 6.0, -6.0, 0.2, -0.2, 1.5, -1.5, 8.0,
        -8.0, 0.3333333333333333, -0.3333333333333333, 2.5, -2.5, 0.9, -0.9, 0.01
    };

    const double PI = std::acos(-1.0);
    vector<double> x(slots, 0.0);
    for (size_t i = 0; i < slots; ++i)
    {
        double b = base[i % base.size()];
        double trend = 0.15 * std::sin(2.0 * PI * static_cast<double>(i) / 37.0)
                     + 0.05 * std::cos(2.0 * PI * static_cast<double>(i) / 19.0);
        double staircase = 0.08 * static_cast<double>(static_cast<int>(i % 11) - 5);
        double sparse = ((i % 53) == 0 ? 2.0 : 0.0) - ((i % 79) == 0 ? 1.5 : 0.0);
        x[i] = b + trend + staircase + sparse;
    }
    return x;
}

static void ensure_dir(const string &dir)
{
#ifdef _WIN32
    string cmd = "if not exist \"" + dir + "\" mkdir \"" + dir + "\"";
#else
    string cmd = "mkdir -p \"" + dir + "\"";
#endif
    int ret = system(cmd.c_str());
    (void)ret;
}

static void write_compare_header(ofstream &out)
{
    out << "op,scale_bits,source,sim_kind,rep,slot,x_real,enc_baseline_real,output_real,error_real,residual_real,theory_std_real,calibrated_std_real,alpha_fresh,mix_weight_core,mix_sigma_core,mix_sigma_tail\n";
}

static void write_slot_feature_header(ofstream &out)
{
    out << "scale_bits,slot,x_real,abs_x_real,mu_resid_he,std_resid_he,skew_resid_he,excess_kurt_resid_he,"
           "pooled_std_resid,slotwise_base_mix_weight_core,slotwise_base_mix_sigma_core,slotwise_base_mix_sigma_tail\n";
}

static double sample_std(const vector<double> &x)
{
    if (x.size() < 2)
    {
        return 0.0;
    }
    double mean = accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
    double acc = 0.0;
    for (double v : x)
    {
        double d = v - mean;
        acc += d * d;
    }
    return sqrt(acc / static_cast<double>(x.size() - 1));
}

static vector<SlotStats> compute_slot_stats(const vector<vector<double>> &he_outputs, const vector<double> &enc_baseline)
{
    size_t reps = he_outputs.size();
    size_t slots = enc_baseline.size();
    vector<SlotStats> stats(slots);

    for (size_t j = 0; j < slots; ++j)
    {
        vector<double> resid(reps, 0.0);
        for (size_t r = 0; r < reps; ++r)
        {
            resid[r] = he_outputs[r][j] - enc_baseline[j];
        }

        double mu = accumulate(resid.begin(), resid.end(), 0.0) / static_cast<double>(reps);
        double m2 = 0.0, m3 = 0.0, m4 = 0.0;
        for (double v : resid)
        {
            double d = v - mu;
            double d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }

        double var = (reps > 1 ? m2 / static_cast<double>(reps - 1) : 0.0);
        double stdv = sqrt(max(0.0, var));
        double skew = numeric_limits<double>::quiet_NaN();
        double exkurt = numeric_limits<double>::quiet_NaN();
        if (stdv > 0.0 && reps >= 4)
        {
            double m2n = m2 / static_cast<double>(reps);
            double m3n = m3 / static_cast<double>(reps);
            double m4n = m4 / static_cast<double>(reps);
            skew = m3n / pow(m2n, 1.5);
            exkurt = m4n / (m2n * m2n) - 3.0;
        }

        stats[j].mu = mu;
        stats[j].std = stdv;
        stats[j].skew = skew;
        stats[j].excess_kurtosis = exkurt;
    }

    return stats;
}

static void dump_slot_feature_rows(
    ofstream &out,
    int scale_bits,
    const vector<double> &x,
    const vector<SlotStats> &stats,
    double pooled_std_resid,
    const ZeroMeanGMM2 &slotwise_base_gmm)
{
    out << setprecision(17);
    for (size_t i = 0; i < x.size(); ++i)
    {
        out << scale_bits << ","
            << i << ","
            << x[i] << ","
            << abs(x[i]) << ","
            << stats[i].mu << ","
            << stats[i].std << ","
            << stats[i].skew << ","
            << stats[i].excess_kurtosis << ","
            << pooled_std_resid << ","
            << slotwise_base_gmm.weight_core << ","
            << slotwise_base_gmm.sigma_core << ","
            << slotwise_base_gmm.sigma_tail << "\n";
    }
}

static double normal_pdf_zero(double x, double sigma)
{
    const double eps = 1e-18;
    sigma = max(sigma, eps);
    static const double INV_SQRT_2PI = 0.39894228040143267794;
    double z = x / sigma;
    return INV_SQRT_2PI / sigma * exp(-0.5 * z * z);
}

static ZeroMeanGMM2 fit_zero_mean_gmm2(const vector<double> &x, int em_iters)
{
    ZeroMeanGMM2 g;
    double global_std = sample_std(x);
    if (!(global_std > 0.0) || x.empty())
    {
        g.weight_core = 1.0;
        g.sigma_core = 0.0;
        g.sigma_tail = 0.0;
        return g;
    }

    double w = 0.88;
    double s1 = max(1e-12, 0.55 * global_std);
    double s2 = max(s1 * 1.5, 1.80 * global_std);

    for (int it = 0; it < em_iters; ++it)
    {
        double sum_r = 0.0;
        double sum_r_x2 = 0.0;
        double sum_1mr = 0.0;
        double sum_1mr_x2 = 0.0;

        for (double xi : x)
        {
            double p1 = w * normal_pdf_zero(xi, s1);
            double p2 = (1.0 - w) * normal_pdf_zero(xi, s2);
            double denom = max(p1 + p2, 1e-300);
            double r = p1 / denom;
            sum_r += r;
            sum_r_x2 += r * xi * xi;
            sum_1mr += (1.0 - r);
            sum_1mr_x2 += (1.0 - r) * xi * xi;
        }

        w = min(0.98, max(0.50, sum_r / static_cast<double>(x.size())));
        s1 = sqrt(max(1e-24, sum_r_x2 / max(sum_r, 1e-18)));
        s2 = sqrt(max(1e-24, sum_1mr_x2 / max(sum_1mr, 1e-18)));

        if (s1 > s2)
        {
            swap(s1, s2);
            w = 1.0 - w;
        }

        s1 = min(s1, 0.98 * global_std);
        s2 = max(s2, 1.02 * global_std);
    }

    g.weight_core = w;
    g.sigma_core = s1;
    g.sigma_tail = s2;
    return g;
}

static double sample_zero_mean_gmm2(const ZeroMeanGMM2 &g, mt19937_64 &rng, normal_distribution<double> &standard_normal)
{
    bernoulli_distribution choose_core(g.weight_core);
    if (choose_core(rng))
    {
        return g.sigma_core * standard_normal(rng);
    }
    return g.sigma_tail * standard_normal(rng);
}

static void dump_rows(
    ofstream &out,
    const string &op,
    int scale_bits,
    const string &source,
    const string &sim_kind,
    int rep,
    const vector<double> &x,
    const vector<double> &enc_baseline,
    const vector<double> &output_real,
    double theory_std_real,
    double calibrated_std_real,
    double alpha_fresh,
    const ZeroMeanGMM2 &gmm)
{
    out << setprecision(17);
    for (size_t i = 0; i < x.size(); ++i)
    {
        double err = output_real[i] - x[i];
        double residual = output_real[i] - enc_baseline[i];
        out << op << ","
            << scale_bits << ","
            << source << ","
            << sim_kind << ","
            << rep << ","
            << i << ","
            << x[i] << ","
            << enc_baseline[i] << ","
            << output_real[i] << ","
            << err << ","
            << residual << ","
            << theory_std_real << ","
            << calibrated_std_real << ","
            << alpha_fresh << ","
            << gmm.weight_core << ","
            << gmm.sigma_core << ","
            << gmm.sigma_tail << "\n";
    }
}

static vector<double> decode_real_slots(CKKSEncoder &encoder, const Plaintext &pt, size_t used_slots)
{
    vector<complex<double>> dec;
    encoder.decode(pt, dec);
    dec.resize(used_slots);
    vector<double> out(used_slots);
    for (size_t i = 0; i < used_slots; ++i)
    {
        out[i] = dec[i].real();
    }
    return out;
}

static vector<double> decode_real_slots(Decryptor &decryptor, CKKSEncoder &encoder, const Ciphertext &ct, size_t used_slots)
{
    Plaintext tmp;
    decryptor.decrypt(ct, tmp);
    return decode_real_slots(encoder, tmp, used_slots);
}

int main()
{
    Config cfg;
    // SEAL default secret key: ternary uniform on {-1, 0, 1}
    // => expected Hamming weight h = 2N/3 (NOT N/2).
    cfg.h = static_cast<int>(2 * cfg.poly_modulus_degree / 3);
    ensure_dir(cfg.out_dir);

    EncryptionParameters parms(scheme_type::ckks);
    parms.set_poly_modulus_degree(cfg.poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(cfg.poly_modulus_degree, cfg.coeff_modulus_bits));

    SEALContext context(parms, true, sec_level_type::tc128);
    auto context_data = context.first_context_data();
    if (!context_data)
    {
        cerr << "SEALContext first_context_data() is null.\n";
        return 1;
    }

    KeyGenerator keygen(context);
    SecretKey secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);

    Encryptor encryptor(context, public_key);
    Decryptor decryptor(context, secret_key);
    CKKSEncoder encoder(context);

    size_t slot_count = encoder.slot_count();
    size_t used_slots = cfg.active_slots > 0 ? static_cast<size_t>(cfg.active_slots) : slot_count;
    used_slots = min(used_slots, slot_count);

    vector<double> x = fixed_real_slots(used_slots);
    vector<double> x_full(slot_count, 0.0);
    copy(x.begin(), x.end(), x_full.begin());

    ofstream out(cfg.out_dir + "/compare_errors.csv");
    write_compare_header(out);

    ofstream slot_feat_out(cfg.out_dir + "/slotwise_feature_summary.csv");
    write_slot_feature_header(slot_feat_out);

    mt19937_64 rng(cfg.seed);
    normal_distribution<double> standard_normal(0.0, 1.0);

    ofstream msg_out(cfg.out_dir + "/fixed_message.csv");
    msg_out << "slot,x_real\n";
    msg_out << setprecision(17);
    for (size_t i = 0; i < x.size(); ++i)
    {
        msg_out << i << "," << x[i] << "\n";
    }

    for (int sb : cfg.scale_bits_list)
    {
        double scale = std::pow(2.0, sb);
        TheoryReal th_enc = theory_encode_real(cfg.poly_modulus_degree, cfg.alpha, sb);
        TheoryReal th_fresh = theory_fresh_real(cfg.poly_modulus_degree, cfg.alpha, cfg.sigma, cfg.h, sb);
        ZeroMeanGMM2 nan_gmm{};

        cout << "=== scale = 2^" << sb << " ===\n";

        Plaintext pt;
        encoder.encode(x_full, scale, pt);

        vector<double> enc_baseline = decode_real_slots(encoder, pt, used_slots);
        dump_rows(out, "encode_only", sb, "he", "none", 0, x, enc_baseline, enc_baseline,
                  th_enc.std_real, th_enc.std_real, numeric_limits<double>::quiet_NaN(), nan_gmm);

        for (int rep = 0; rep < cfg.sim_reps_encode; ++rep)
        {
            vector<double> out_sim(used_slots);
            for (size_t i = 0; i < used_slots; ++i)
            {
                out_sim[i] = x[i] + th_enc.std_real * standard_normal(rng);
            }
            dump_rows(out, "encode_only", sb, "sim", "encode_theory_gaussian", rep, x, enc_baseline, out_sim,
                      th_enc.std_real, th_enc.std_real, numeric_limits<double>::quiet_NaN(), nan_gmm);
        }

        vector<vector<double>> fresh_he_outputs(cfg.fresh_reps, vector<double>(used_slots, 0.0));
        vector<double> pooled_residuals;
        pooled_residuals.reserve(static_cast<size_t>(cfg.fresh_reps) * used_slots);

        for (int rep = 0; rep < cfg.fresh_reps; ++rep)
        {
            Ciphertext ct;
            encryptor.encrypt(pt, ct);
            vector<double> out_fresh = decode_real_slots(decryptor, encoder, ct, used_slots);
            fresh_he_outputs[rep] = out_fresh;
            for (size_t i = 0; i < used_slots; ++i)
            {
                pooled_residuals.push_back(out_fresh[i] - enc_baseline[i]);
            }
        }

        double fresh_calibrated_std = sample_std(pooled_residuals);
        double fresh_alpha = (th_fresh.std_real > 0.0 ? fresh_calibrated_std / th_fresh.std_real : numeric_limits<double>::quiet_NaN());
        ZeroMeanGMM2 gmm = fit_zero_mean_gmm2(pooled_residuals, cfg.gmm_em_iters);

        vector<SlotStats> slot_stats = compute_slot_stats(fresh_he_outputs, enc_baseline);
        vector<double> standardized_pooled;
        standardized_pooled.reserve(static_cast<size_t>(cfg.fresh_reps) * used_slots);
        for (size_t j = 0; j < used_slots; ++j)
        {
            if (!(slot_stats[j].std > 1e-15))
            {
                continue;
            }
            for (int rep = 0; rep < cfg.fresh_reps; ++rep)
            {
                double resid = fresh_he_outputs[rep][j] - enc_baseline[j];
                standardized_pooled.push_back((resid - slot_stats[j].mu) / slot_stats[j].std);
            }
        }
        ZeroMeanGMM2 slotwise_base_gmm = fit_zero_mean_gmm2(standardized_pooled, cfg.gmm_em_iters);

        cout << "  theory fresh std_real          = " << th_fresh.std_real << "\n";
        cout << "  HE pooled residual std_real    = " << fresh_calibrated_std << "\n";
        cout << "  alpha_fresh                    = " << fresh_alpha << "\n";
        cout << "  Global GMM weight_core         = " << gmm.weight_core << "\n";
        cout << "  Global GMM sigma_core          = " << gmm.sigma_core << "\n";
        cout << "  Global GMM sigma_tail          = " << gmm.sigma_tail << "\n";
        cout << "  Slotwise-base GMM weight_core  = " << slotwise_base_gmm.weight_core << "\n";
        cout << "  Slotwise-base GMM sigma_core   = " << slotwise_base_gmm.sigma_core << "\n";
        cout << "  Slotwise-base GMM sigma_tail   = " << slotwise_base_gmm.sigma_tail << "\n";

        dump_slot_feature_rows(slot_feat_out, sb, x, slot_stats, fresh_calibrated_std, slotwise_base_gmm);

        for (int rep = 0; rep < cfg.fresh_reps; ++rep)
        {
            dump_rows(out, "fresh", sb, "he", "none", rep, x, enc_baseline, fresh_he_outputs[rep],
                      th_fresh.std_real, fresh_calibrated_std, fresh_alpha, gmm);
        }

        for (int rep = 0; rep < cfg.sim_reps_fresh; ++rep)
        {
            vector<double> out_sim_g(used_slots);
            vector<double> out_sim_mix(used_slots);
            vector<double> out_sim_slot_g(used_slots);
            vector<double> out_sim_slot_mix(used_slots);
            for (size_t i = 0; i < used_slots; ++i)
            {
                out_sim_g[i] = enc_baseline[i] + fresh_calibrated_std * standard_normal(rng);
                out_sim_mix[i] = enc_baseline[i] + sample_zero_mean_gmm2(gmm, rng, standard_normal);
                out_sim_slot_g[i] = enc_baseline[i] + slot_stats[i].mu + slot_stats[i].std * standard_normal(rng);
                out_sim_slot_mix[i] = enc_baseline[i] + slot_stats[i].mu + slot_stats[i].std * sample_zero_mean_gmm2(slotwise_base_gmm, rng, standard_normal);
            }
            dump_rows(out, "fresh", sb, "sim", "fresh_calibrated_global_gaussian", rep, x, enc_baseline, out_sim_g,
                      th_fresh.std_real, fresh_calibrated_std, fresh_alpha, gmm);
            dump_rows(out, "fresh", sb, "sim", "fresh_calibrated_gmm2_zero_mean", rep, x, enc_baseline, out_sim_mix,
                      th_fresh.std_real, fresh_calibrated_std, fresh_alpha, gmm);
            dump_rows(out, "fresh", sb, "sim", "fresh_slotwise_locscale_gaussian", rep, x, enc_baseline, out_sim_slot_g,
                      th_fresh.std_real, fresh_calibrated_std, fresh_alpha, slotwise_base_gmm);
            dump_rows(out, "fresh", sb, "sim", "fresh_slotwise_locscale_gmm2", rep, x, enc_baseline, out_sim_slot_mix,
                      th_fresh.std_real, fresh_calibrated_std, fresh_alpha, slotwise_base_gmm);
        }
    }

    cout << "Wrote: " << cfg.out_dir + "/compare_errors.csv" << "\n";
    cout << "Wrote: " << cfg.out_dir + "/fixed_message.csv" << "\n";
    cout << "Wrote: " << cfg.out_dir + "/slotwise_feature_summary.csv" << "\n";
    return 0;
}
