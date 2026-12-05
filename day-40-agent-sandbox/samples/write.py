# Writes a file: allowed, but it must land inside the sandbox's temp
# directory, never in the caller's project directory.
with open("out.txt", "w") as fh:
    fh.write("written inside the sandbox\n")
print("wrote out.txt")
