#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script to fix encoding of documentation files
Converts all .MD files to UTF-8 with BOM
"""

import os
from pathlib import Path

# Get project root
project_root = Path(__file__).parent

print("=" * 60)
print("FIXING FILE ENCODINGS")
print("=" * 60)
print()

# Files to fix
files_to_fix = [
    'README.MD',
    'Mathematical_and_Algorithms.MD',
    'REPORT.MD',
    'latex_report/README.txt',
    'latex_report/main.tex'
]

for file_path in files_to_fix:
    full_path = project_root / file_path

    if not full_path.exists():
        print(f"SKIP: {file_path} (not found)")
        continue

    try:
        # Read file with different encodings
        content = None

        # Try UTF-8 first
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except:
            pass

        # Try Windows-1251
        if content is None:
            try:
                with open(full_path, 'r', encoding='windows-1251') as f:
                    content = f.read()
            except:
                pass

        # Try CP866
        if content is None:
            try:
                with open(full_path, 'r', encoding='cp866') as f:
                    content = f.read()
            except:
                pass

        # Try latin-1 as fallback
        if content is None:
            with open(full_path, 'r', encoding='latin-1') as f:
                content = f.read()

        # Write back with UTF-8 BOM
        with open(full_path, 'w', encoding='utf-8-sig') as f:
            f.write(content)

        print(f"OK: {file_path}")

    except Exception as e:
        print(f"ERROR: {file_path} - {e}")

print()
print("=" * 60)
print("ENCODING FIX COMPLETE")
print("=" * 60)
print()
print("All files have been converted to UTF-8 with BOM")
print("You can now open them in any text editor")
