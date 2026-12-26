#!/usr/bin/env python
"""
Quick Fix: NumPy Compatibility Checker and Resolver
====================================================
This script checks your NumPy version and helps fix SHAP compatibility issues.
"""

import sys
import subprocess

def check_numpy_version():
    """Check current NumPy version"""
    try:
        import numpy as np
        version = np.__version__
        major_version = int(version.split('.')[0])
        
        print("=" * 70)
        print("NumPy Version Check")
        print("=" * 70)
        print(f"\nCurrent NumPy version: {version}")
        
        if major_version >= 2:
            print("\n⚠️  WARNING: You have NumPy 2.x installed!")
            print("    SHAP requires NumPy 1.x for compatibility.")
            print("\n    This is causing your error:")
            print("    'A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x'")
            return False
        else:
            print("\n✅ Good! You have NumPy 1.x installed.")
            print("   This version is compatible with SHAP.")
            return True
            
    except ImportError:
        print("\n❌ NumPy is not installed!")
        return False

def check_shap():
    """Check if SHAP is installed"""
    try:
        import shap
        print(f"\n✅ SHAP is installed (version: {shap.__version__})")
        return True
    except ImportError:
        print("\n⚠️  SHAP is not installed")
        return False

def check_xgboost():
    """Check if XGBoost is installed"""
    try:
        import xgboost as xgb
        print(f"✅ XGBoost is installed (version: {xgb.__version__})")
        return True
    except ImportError:
        print("\n⚠️  XGBoost is not installed")
        return False

def offer_fix():
    """Offer to fix NumPy version"""
    print("\n" + "=" * 70)
    print("Automatic Fix")
    print("=" * 70)
    print("\nWould you like to downgrade NumPy to version 1.x now?")
    print("This will run: pip install 'numpy<2.0' --force-reinstall")
    
    response = input("\nProceed with fix? (yes/no): ").strip().lower()
    
    if response in ['yes', 'y']:
        print("\n🔧 Downgrading NumPy...")
        try:
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', 
                'numpy<2.0', '--force-reinstall'
            ])
            print("\n✅ NumPy downgrade complete!")
            print("   Please restart your Python environment and run this script again.")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Error during installation: {e}")
            print("\n   Please try manually:")
            print("   pip install 'numpy<2.0' --force-reinstall")
            return False
    else:
        print("\n⏭️  Skipping automatic fix.")
        print("\nTo fix manually, run:")
        print("   pip install 'numpy<2.0' --force-reinstall")
        return False

def main():
    """Main execution"""
    print("\n" + "🔍" * 35)
    print(" " * 15 + "NumPy Compatibility Checker")
    print("🔍" * 35 + "\n")
    
    # Check NumPy
    numpy_ok = check_numpy_version()
    
    # Check SHAP
    shap_installed = check_shap()
    
    # Check XGBoost
    xgb_installed = check_xgboost()
    
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    
    if numpy_ok and shap_installed and xgb_installed:
        print("\n🎉 All dependencies are correctly installed!")
        print("   You should be able to run the training script without issues.")
        print("\n   Run: python ai_text_detection_training.py")
    else:
        print("\n⚠️  Some issues detected:")
        if not numpy_ok:
            print("   • NumPy version is incompatible (need 1.x, not 2.x)")
        if not shap_installed:
            print("   • SHAP is not installed")
        if not xgb_installed:
            print("   • XGBoost is not installed")
        
        print("\n📋 Recommended actions:")
        if not numpy_ok:
            print("   1. Downgrade NumPy: pip install 'numpy<2.0' --force-reinstall")
        if not shap_installed:
            print("   2. Install SHAP: pip install shap")
        if not xgb_installed:
            print("   3. Install XGBoost: pip install xgboost")
        
        print("\n   Or install all at once:")
        print("   pip install -r requirements.txt")
        
        if not numpy_ok:
            print("\n")
            offer_fix()
    
    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()