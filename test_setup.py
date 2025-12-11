# test_setup.py - Verify all packages are installed correctly

import sys
print(f"Python version: {sys.version}")

import transformers
print(f"Transformers: {transformers.__version__}")

import torch
print(f"PyTorch: {torch.__version__}")

import flask
print(f"Flask: {flask.__version__}")

print("\n✅ All packages installed successfully!")
print("You're ready to start building!")
