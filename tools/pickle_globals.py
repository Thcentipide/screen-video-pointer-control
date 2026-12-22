"""List every global (class or function) a torch checkpoint's pickle refers to, without unpickling it."""
import sys, zipfile, pickletools, collections
z = zipfile.ZipFile(sys.argv[1])
name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
data = z.read(name)
found, strings = collections.Counter(), []
for op, arg, pos in pickletools.genops(data):
    if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
        strings.append(arg)
    elif op.name == "GLOBAL":
        found[arg.replace(" ", ".")] += 1
    elif op.name == "STACK_GLOBAL":
        found[f"{strings[-2]}.{strings[-1]}"] += 1
    elif op.name in ("REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"):
        pass
print(name, len(data), "bytes")
for g, n in sorted(found.items()):
    print(f"{n:6d}  {g}")
