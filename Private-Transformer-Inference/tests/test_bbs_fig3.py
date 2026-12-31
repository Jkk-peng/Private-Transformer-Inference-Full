import unittest

from py_ecc.optimized_bls12_381 import G2, curve_order, multiply

from bbs_fig3 import BBSSignature, kg, setup, sign, verify


class SequenceRandBelow:
    def __init__(self, *values):
        self.values = list(values)

    def __call__(self, upper):
        if not self.values:
            raise AssertionError("deterministic sampler exhausted")
        return self.values.pop(0) % upper


class BBSFigure3Tests(unittest.TestCase):
    def test_setup_keygen_sign_verify_round_trip(self):
        params = setup(ell=3, randbelow=SequenceRandBelow(10, 20, 30, 40, 50))
        keys = kg(params, randbelow=SequenceRandBelow(123456))
        message = (1, 2, 3)

        signature = sign(params, keys.sk, message, randbelow=SequenceRandBelow(98765))

        self.assertTrue(verify(params, keys.vk, message, signature))

    def test_verify_rejects_changed_message(self):
        params = setup(ell=2, randbelow=SequenceRandBelow(1, 2, 3, 4))
        keys = kg(params, randbelow=SequenceRandBelow(5))
        signature = sign(params, keys.sk, (7, 8), randbelow=SequenceRandBelow(9))

        self.assertFalse(verify(params, keys.vk, (7, 9), signature))

    def test_verify_rejects_changed_signature_scalar(self):
        params = setup(ell=2, randbelow=SequenceRandBelow(11, 12, 13, 14))
        keys = kg(params, randbelow=SequenceRandBelow(15))
        message = (16, 17)
        signature = sign(params, keys.sk, message, randbelow=SequenceRandBelow(18))
        tampered = BBSSignature(A=signature.A, e=(signature.e + 1) % curve_order)

        self.assertFalse(verify(params, keys.vk, message, tampered))

    def test_verify_rejects_changed_public_key(self):
        params = setup(ell=1, randbelow=SequenceRandBelow(21, 22, 23))
        keys = kg(params, randbelow=SequenceRandBelow(24))
        message = (25,)
        signature = sign(params, keys.sk, message, randbelow=SequenceRandBelow(26))
        wrong_vk = multiply(params.g2, 27)

        self.assertFalse(verify(params, wrong_vk, message, signature))

    def test_keygen_allows_zero_secret_and_still_verifies(self):
        params = setup(ell=1, randbelow=SequenceRandBelow(31, 32, 33))
        keys = kg(params, randbelow=SequenceRandBelow(0))
        message = (34,)
        signature = sign(params, keys.sk, message, randbelow=SequenceRandBelow(35))

        self.assertTrue(verify(params, keys.vk, message, signature))

    def test_sign_resamples_zero_denominator(self):
        params = setup(ell=1, randbelow=SequenceRandBelow(41, 42, 43))
        sk = 5
        vk = multiply(params.g2, sk)
        message = (44,)
        bad_e = curve_order - sk

        signature = sign(
            params,
            sk,
            message,
            randbelow=SequenceRandBelow(bad_e, 45),
        )

        self.assertEqual(signature.e, 45)
        self.assertTrue(verify(params, vk, message, signature))

    def test_invalid_message_length_and_scalars_raise(self):
        params = setup(ell=2, randbelow=SequenceRandBelow(51, 52, 53, 54))
        keys = kg(params, randbelow=SequenceRandBelow(55))

        with self.assertRaises(ValueError):
            sign(params, keys.sk, (1,), randbelow=SequenceRandBelow(56))
        with self.assertRaises(ValueError):
            sign(params, keys.sk, (1, curve_order), randbelow=SequenceRandBelow(57))
        with self.assertRaises(TypeError):
            sign(params, keys.sk, "not a scalar vector", randbelow=SequenceRandBelow(58))

    def test_verify_returns_false_for_malformed_group_elements(self):
        params = setup(ell=1, randbelow=SequenceRandBelow(61, 62, 63))
        keys = kg(params, randbelow=SequenceRandBelow(64))
        signature = sign(params, keys.sk, (65,), randbelow=SequenceRandBelow(66))

        malformed_signature = BBSSignature(A=G2, e=signature.e)

        self.assertFalse(verify(params, keys.vk, (65,), malformed_signature))


if __name__ == "__main__":
    unittest.main()
