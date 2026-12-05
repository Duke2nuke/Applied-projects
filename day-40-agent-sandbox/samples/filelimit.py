# Writes far more than the file-size limit allows: the SIGXFSZ
# handler must stop it with the file-limit verdict.
with open("big.bin", "wb") as fh:
    chunk = b"x" * (1024 * 1024)
    for _ in range(50):
        fh.write(chunk)
print("finished writing (this line should never print)")
