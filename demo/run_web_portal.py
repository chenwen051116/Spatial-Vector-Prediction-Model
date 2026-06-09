#!/usr/bin/env python3
"""
Spatial Vector v2 Web Portal - Startup Script
Cross-platform (Windows, Mac, Linux) startup helper
"""

import os
import sys
import subprocess
from pathlib import Path

def main():
    print("=" * 70)
    print("🚀 Spatial Vector v2 Web Portal - Quick Start")
    print("=" * 70)
    print()

    # Get project root
    project_root = Path.cwd()
    venv_path = project_root / "venv_qwen3"
    
    # Check virtual environment
    if not venv_path.exists():
        print("❌ Virtual environment not found!")
        print(f"Expected location: {venv_path}")
        print("Please run this script from the project root directory.")
        sys.exit(1)
    
    print("📦 Virtual environment found")
    print(f"   Location: {venv_path}")
    print()

    # Determine Python executable based on OS
    if sys.platform == "win32":
        python_exe = venv_path / "Scripts" / "python.exe"
        pip_exe = venv_path / "Scripts" / "pip.exe"
    else:
        python_exe = venv_path / "bin" / "python"
        pip_exe = venv_path / "bin" / "pip"

    if not python_exe.exists():
        print(f"❌ Python executable not found at {python_exe}")
        sys.exit(1)

    print(f"✓ Using Python: {python_exe}")
    print()

    # Check if Flask is installed
    print("🔍 Checking dependencies...")
    flask_check = subprocess.run(
        [str(python_exe), "-c", "import flask"],
        capture_output=True
    )

    if flask_check.returncode != 0:
        print("⬇️  Flask not found, installing...")
        subprocess.run([
            str(pip_exe), "install",
            "Flask==3.0.0", "Werkzeug==3.0.1",
            "-q"
        ])
        print("✓ Flask installed")
    else:
        print("✓ Flask already installed")

    print()

    # Create uploads directory
    uploads_dir = project_root / "qwen3_vl_spatial" / "uploads"
    if not uploads_dir.exists():
        uploads_dir.mkdir(parents=True, exist_ok=True)
        print("✓ Created uploads directory")
        print()

    # Start web app
    print("=" * 70)
    print("🌐 Starting Web Portal...")
    print("=" * 70)
    print()
    print("⏳ Loading model (this may take 30-60 seconds on first run)...")
    print()

    web_app_path = project_root / "qwen3_vl_spatial" / "web_app_v2.py"
    
    try:
        subprocess.run([str(python_exe), str(web_app_path)])
    except KeyboardInterrupt:
        print()
        print()
        print("✓ Web portal stopped by user")
        print()
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
