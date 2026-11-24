"""Entry point for the exact, authorised remaining MINI annotation list."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.phase2d_v3_recovery import run

if __name__=="__main__":run()
