# Memory hog: grows a list of 1 MiB chunks until the address-space
# limit raises MemoryError.
chunks = []
while True:
    chunks.append(bytearray(1024 * 1024))
