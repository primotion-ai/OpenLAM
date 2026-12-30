"""Plan, serve, run or collect DexJoCo-X jobs using the shared OpenWAM tools."""

from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    tools = Path(__file__).resolve().parents[3] / "wam-openlam" / "eval" / "tools"
    if sys.argv[1:] in ([], ["-h"], ["--help"]):
        print("Usage: python run.py {plan,serve,client,collect} [options]")
        print("Use --help after an action for the shared launcher options.")
        sys.exit(0)
    collect = sys.argv[1] == "collect"
    script = tools / ("collect.py" if collect else "run.py")
    args = sys.argv[2:] if collect else sys.argv[1:]
    sys.path.insert(0, str(tools))
    sys.argv = [str(script), "dexjocox", *args]
    runpy.run_path(str(script), run_name="__main__")
