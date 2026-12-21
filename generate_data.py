"""Generate the single synthetic regression example (no external data)."""
from pathlib import Path
import numpy as np


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, (320, 6))
    y = (6 + 1.2*X[:, 0] - 0.8*X[:, 1] + np.sin(2*X[:, 2])
         + 0.7*X[:, 3]*X[:, 4] + 0.2*X[:, 5] + rng.normal(0, 0.2, len(X)))
    path = Path(__file__).parent / "data" / "regression.csv"
    np.savetxt(path, np.column_stack((X, y)), delimiter=",", fmt="%.16e",
               header="x1,x2,x3,x4,x5,x6,target", comments="")


if __name__ == "__main__":
    main()
