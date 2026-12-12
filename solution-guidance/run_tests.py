import sys
import unittest

suite = unittest.defaultTestLoader.discover("unittests")
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
