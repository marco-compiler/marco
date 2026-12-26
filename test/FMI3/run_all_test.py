import subprocess
import sys
import runpy

script = sys.argv[1]
fmu = sys.argv[2]

cases = runpy.run_path(script)["CASES"]
failed = []

for name in cases:
    print(f"\n--- Test: {name} ---", flush=True)

    result = subprocess.run([
        sys.executable, script, fmu, "--case", name
    ])

    if result.returncode != 0:
        failed.append(name)

print("\n--- Test summary ---")
print(f"Passed: {len(cases) - len(failed)}/{len(cases)}")
print(f"Failed: {len(failed)}/{len(cases)}")

for name in failed:
    print(f"  FAIL: {name}")

sys.exit(1 if failed else 0)