# Tries to read a secret from the environment: the stripped env must
# hide it.
import os

print("SECRET seen by snippet:", "SANDBOX_TEST_SECRET" in os.environ)
print("HOME seen by snippet:", os.environ.get("HOME", "<missing>"))
