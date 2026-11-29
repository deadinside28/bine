# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""scripts/build_identity.py: the official mark's signature and the first log line."""
from paths import ROOT
import base64
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('build_identity', ROOT / 'scripts/build_identity.py')
build_identity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_identity)

# Made by OpenSSL for MESSAGE, not by this module: it pins both the signer and the verifier.
SEED = bytes.fromhex('30aa938caa57872781268113017aed90d8ee9b8a639a18d2fa66d2ba9393f495')
PUBLIC = bytes.fromhex('f09cce6094f59af1562011f269ba3d5d003a24c682af76bf5d1a093fee533fbf')
SIGNATURE = bytes.fromhex(
    '887649976dedc4ec049d1cdd6d4bf265f45a2871562f9f51c9b738fd5eaf4bdf'
    '23d5383b968df5fadc3b2701bebdc0b39e73f39b045373a649a70c1f94a5fa06')
MESSAGE = b'bine-build-identity-test\n'
# The same key as PKCS#8 DER, as OpenSSL writes it (source of the raw 32-byte seed above).
OPENSSL_KEY_DER = bytes.fromhex(
    '302e020100300506032b65700422042030aa938caa57872781268113017aed90'
    'd8ee9b8a639a18d2fa66d2ba9393f495')
COMMIT = '9526773abcdef0123456789abcdef0123456789a'


class BuildIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_ed25519_matches_openssl(self):
        self.assertEqual(build_identity.public_key(SEED), PUBLIC)
        self.assertEqual(build_identity.sign(SEED, MESSAGE), SIGNATURE)
        self.assertTrue(build_identity.verify(PUBLIC, MESSAGE, SIGNATURE))
        self.assertFalse(build_identity.verify(PUBLIC, MESSAGE + b'!', SIGNATURE))

    def test_official_line_is_exact_and_verifies(self):
        text = build_identity.create_text(version='0.7', commit=COMMIT, tree='clean',
                                          official=True, seed=SEED)
        identity = build_identity.parse(text)
        self.assertEqual(identity.line, 'bine 0.7 (9526773) official build')
        self.assertTrue(build_identity.verify_identity(identity))
        self.assertTrue(build_identity.verify_identity(identity, trusted=PUBLIC))
        self.assertFalse(build_identity.verify_identity(identity, trusted=b'\x00' * 32))

    def test_unofficial_line_and_no_signature(self):
        text = build_identity.create_text(version='0.7', commit=COMMIT, tree='dirty',
                                          official=False)
        identity = build_identity.parse(text)
        self.assertEqual(identity.line,
                         'bine 0.7 (9526773-dirty) unofficial build (fork/self-built)')
        self.assertIsNone(identity.signature)
        self.assertFalse(build_identity.verify_identity(identity))

    def test_official_without_a_key_or_commit_is_refused(self):
        with self.assertRaises(build_identity.BuildIdentityError):
            build_identity.create_text(version='0.7', commit=COMMIT, tree='clean', official=True)
        for commit in ('unknown', 'unknown123'):
            with self.assertRaises(build_identity.BuildIdentityError):
                build_identity.create_text(version='0.7', commit=commit, tree='clean',
                                           official=True, seed=SEED)

    def test_edits_break_the_signature(self):
        text = build_identity.create_text(version='0.7', commit=COMMIT, tree='clean',
                                          official=True, seed=SEED)
        for edited in (text.replace('version 0.7', 'version 0.8'),
                       text.replace('bine 0.7', 'bine 9.9'),
                       text.replace('official build', 'official build ')):
            with self.assertRaises(build_identity.BuildIdentityError):
                build_identity.parse(edited)
        # A syntactically valid replacement key leaves the manifest parseable but the signature
        # is over the original public key, so the official mark must not verify.
        other = base64.b64encode(b'\x02' * 32).decode()
        identity = build_identity.parse(text.replace(
            base64.b64encode(PUBLIC).decode(), other))
        self.assertFalse(build_identity.verify_identity(identity))

    def test_mode_or_line_edits_are_refused(self):
        official = build_identity.create_text(version='0.7', commit=COMMIT, tree='clean',
                                              official=True, seed=SEED)
        # An unsigned file cannot become official by editing the visible line, and a signed file
        # cannot hide its signature behind "mode unofficial" while keeping the official line.
        with self.assertRaises(build_identity.BuildIdentityError):
            build_identity.parse(official.replace('mode official', 'mode unofficial'))
        unofficial = build_identity.create_text(version='0.7', commit=COMMIT, tree='clean',
                                                official=False)
        with self.assertRaises(build_identity.BuildIdentityError):
            build_identity.parse(unofficial.replace('unofficial build', 'official build'))

    def test_signed_unknown_commit_is_not_official(self):
        public = build_identity.public_key(SEED)
        for commit in ('unknown', 'unknown123'):  # both render as the short hash "unknown"
            lines = build_identity._manifest('0.7', commit, 'clean', 'official')
            lines.append(f'public-key {base64.b64encode(public).decode()}')
            message = ('\n'.join(lines) + '\n').encode()
            lines.append('signature ' + base64.b64encode(build_identity.sign(SEED, message)).decode())
            # The invariant holds even for a correctly signed file: create_text() refuses to make
            # one, parse() refuses to accept one, so no caller can print "official build" with no
            # commit.
            with self.assertRaises(build_identity.BuildIdentityError):
                build_identity.parse('\n'.join(lines) + '\n')

    def test_resolve_line_uses_the_file_and_downgrades_a_bad_mark(self):
        self.root.joinpath('VERSION').write_text('0.7\n', encoding='utf-8')
        text = build_identity.create_text(version='0.7', commit=COMMIT, tree='clean',
                                          official=True, seed=SEED)
        path = self.root / 'out' / 'build-id'
        path.parent.mkdir()
        path.write_text(text, encoding='utf-8')
        self.assertEqual(build_identity.resolve_line(self.root),
                         'bine 0.7 (9526773) official build')
        # A source run ignores the manifest; the commit depends on the environment, so only the
        # mode is asserted.
        self.assertTrue(build_identity.resolve_line(self.root, checkout=True).endswith(
            'unofficial build (fork/self-built)'))
        for edited in (text.replace('mode official', 'mode unofficial'),
                       text.replace('version 0.7', 'version 0.8')):
            path.write_text(edited, encoding='utf-8')
            line = build_identity.resolve_line(self.root)
            self.assertTrue(line.endswith('unofficial build (fork/self-built)'), line)
        # Structural checks pass, but the signature is wrong: the downgrade path that every log
        # relies on must catch it, not only verify_identity().
        lines = [('signature ' + base64.b64encode(bytes(64)).decode())
                 if line.startswith('signature ') else line for line in text.splitlines()]
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        self.assertFalse(build_identity.verify_identity(build_identity.parse(path.read_text())))
        self.assertTrue(build_identity.resolve_line(self.root).endswith(
            'unofficial build (fork/self-built)'))

    def test_reads_raw_and_pkcs8_keys(self):
        raw = self.root / 'raw.key'
        raw.write_bytes(SEED)
        self.assertEqual(build_identity.read_seed(raw), SEED)
        der = self.root / 'openssl.key'
        der.write_bytes(OPENSSL_KEY_DER)
        self.assertEqual(build_identity.read_seed(der), SEED)


if __name__ == '__main__':
    unittest.main()
