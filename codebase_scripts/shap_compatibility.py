#!/usr/bin/env python
"""
Quick SHAP Compatibility Test
==============================
This script tests if SHAP works with your XGBoost installation
before running the full pipeline.
"""

import sys

def test_imports():
    """Test if all required packages are installed"""
    print("=" * 70)
    print("Step 1: Testing Package Imports")
    print("=" * 70)
    
    packages = {
        'numpy': None,
        'pandas': None,
        'sklearn': None,
        'xgboost': None,
        'shap': None,
        'matplotlib': None
    }
    
    all_ok = True
    
    for package in packages:
        try:
            if package == 'sklearn':
                import sklearn
                packages[package] = sklearn.__version__
            else:
                mod = __import__(package)
                packages[package] = mod.__version__
            print(f"✅ {package:15s} version: {packages[package]}")
        except ImportError:
            print(f"❌ {package:15s} NOT INSTALLED")
            all_ok = False
    
    print()
    return all_ok, packages

def test_numpy_version(packages):
    """Check if NumPy version is compatible"""
    print("=" * 70)
    print("Step 2: NumPy Compatibility Check")
    print("=" * 70)
    
    import numpy as np
    major_version = int(packages['numpy'].split('.')[0])
    
    if major_version >= 2:
        print(f"⚠️  WARNING: NumPy {packages['numpy']} detected")
        print("   SHAP works best with NumPy 1.x")
        print("   Recommend: pip install 'numpy<2.0' --force-reinstall")
        return False
    else:
        print(f"✅ NumPy {packages['numpy']} is compatible")
        return True

def test_xgboost_shap_basic():
    """Test basic XGBoost + SHAP functionality"""
    print("\n" + "=" * 70)
    print("Step 3: Basic XGBoost + SHAP Test")
    print("=" * 70)
    
    try:
        import xgboost as xgb
        import shap
        import numpy as np
        from sklearn.datasets import make_classification
        
        print("\n📊 Creating sample dataset...")
        X, y = make_classification(n_samples=100, n_features=10, random_state=42)
        print(f"   Dataset shape: {X.shape}")
        
        print("\n🤖 Training XGBoost model...")
        model = xgb.XGBClassifier(
            eval_metric='logloss',
            random_state=42,
            n_estimators=10,  # Small for quick test
            max_depth=3
        )
        model.fit(X, y)
        print("   ✅ Model trained successfully")
        
        return True, model, X
        
    except Exception as e:
        print(f"\n❌ Basic test failed: {e}")
        return False, None, None

def test_shap_strategies(model, X):
    """Test different SHAP explainer strategies"""
    print("\n" + "=" * 70)
    print("Step 4: Testing SHAP Explainer Strategies")
    print("=" * 70)
    
    import shap
    
    X_sample = X[:50]  # Use subset for faster testing
    results = {}
    
    # Strategy 1: TreeExplainer with model_output='raw'
    print("\n🔧 Strategy 1: TreeExplainer(model_output='raw')...")
    try:
        explainer = shap.TreeExplainer(model, model_output='raw')
        shap_values = explainer(X_sample)
        print("   ✅ SUCCESS!")
        results['TreeExplainer(raw)'] = True
    except Exception as e:
        print(f"   ❌ Failed: {str(e)[:80]}")
        results['TreeExplainer(raw)'] = False
    
    # Strategy 2: TreeExplainer with model_output='probability'
    print("\n🔧 Strategy 2: TreeExplainer(model_output='probability')...")
    try:
        explainer = shap.TreeExplainer(model, model_output='probability')
        shap_values = explainer(X_sample)
        print("   ✅ SUCCESS!")
        results['TreeExplainer(probability)'] = True
    except Exception as e:
        print(f"   ❌ Failed: {str(e)[:80]}")
        results['TreeExplainer(probability)'] = False
    
    # Strategy 3: TreeExplainer with feature_perturbation
    print("\n🔧 Strategy 3: TreeExplainer(feature_perturbation)...")
    try:
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation='tree_path_dependent'
        )
        shap_values = explainer(X_sample)
        print("   ✅ SUCCESS!")
        results['TreeExplainer(perturbation)'] = True
    except Exception as e:
        print(f"   ❌ Failed: {str(e)[:80]}")
        results['TreeExplainer(perturbation)'] = False
    
    # Strategy 4: General Explainer with wrapper
    print("\n🔧 Strategy 4: Explainer with predict_proba wrapper...")
    try:
        def model_predict(X):
            return model.predict_proba(X)[:, 1]
        
        masker = shap.maskers.Independent(X_sample, max_samples=50)
        explainer = shap.Explainer(model_predict, masker)
        shap_values = explainer(X_sample[:10])  # Small subset for speed
        print("   ✅ SUCCESS!")
        results['Explainer(wrapper)'] = True
    except Exception as e:
        print(f"   ❌ Failed: {str(e)[:80]}")
        results['Explainer(wrapper)'] = False
    
    # Strategy 5: KernelExplainer
    print("\n🔧 Strategy 5: KernelExplainer...")
    print("   (This may take 30-60 seconds...)")
    try:
        background = shap.sample(X_sample, min(20, len(X_sample)))
        
        def predict_fn(X):
            return model.predict_proba(X)[:, 1]
        
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X_sample[:5])  # Very small subset
        print("   ✅ SUCCESS!")
        results['KernelExplainer'] = True
    except Exception as e:
        print(f"   ❌ Failed: {str(e)[:80]}")
        results['KernelExplainer'] = False
    
    return results

def print_recommendations(results):
    """Print recommendations based on test results"""
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)
    
    working_strategies = [k for k, v in results.items() if v]
    
    if len(working_strategies) > 0:
        print("\n✅ GOOD NEWS: SHAP is working!")
        print(f"\nWorking strategies ({len(working_strategies)}/{len(results)}):")
        for strategy in working_strategies:
            print(f"   ✓ {strategy}")
        
        print("\n📝 What this means:")
        print("   • You can run the full pipeline successfully")
        print("   • The script will automatically use the first working strategy")
        print("   • No action needed - just run:")
        print("     python ai_text_detection_training_FIXED.py")
        
        if 'TreeExplainer(raw)' in working_strategies or \
           'TreeExplainer(probability)' in working_strategies:
            print("\n⚡ PERFORMANCE: TreeExplainer is available (fastest option)")
        elif 'Explainer(wrapper)' in working_strategies:
            print("\n⏱️  PERFORMANCE: Using general Explainer (moderate speed)")
        else:
            print("\n🐌 PERFORMANCE: Only KernelExplainer available (slower but reliable)")
    
    else:
        print("\n❌ PROBLEM: No SHAP strategies are working!")
        print("\n🔧 Recommended fixes:")
        print("\n   Option 1: Install compatible versions")
        print("   pip uninstall xgboost shap -y")
        print("   pip install xgboost==1.7.6 shap==0.44.0")
        print("\n   Option 2: Try latest versions")
        print("   pip install --upgrade xgboost shap")
        print("\n   Option 3: Use fresh environment")
        print("   conda create -n shap_test python=3.10")
        print("   conda activate shap_test")
        print("   pip install xgboost==1.7.6 shap==0.44.0 scikit-learn pandas numpy")

def main():
    """Run all tests"""
    print("\n" + "🔍" * 35)
    print(" " * 15 + "SHAP Compatibility Test")
    print("🔍" * 35 + "\n")
    
    # Step 1: Test imports
    imports_ok, packages = test_imports()
    if not imports_ok:
        print("\n⚠️  Some packages are missing. Install them first:")
        print("   pip install -r requirements.txt")
        return
    
    # Step 2: Check NumPy
    numpy_ok = test_numpy_version(packages)
    
    # Step 3: Basic XGBoost test
    basic_ok, model, X = test_xgboost_shap_basic()
    if not basic_ok:
        print("\n⚠️  Basic XGBoost test failed. Check your installation.")
        return
    
    # Step 4: Test SHAP strategies
    results = test_shap_strategies(model, X)
    
    # Step 5: Print recommendations
    print_recommendations(results)
    
    # Final summary
    print("\n" + "=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)
    
    working_count = sum(results.values())
    total_count = len(results)
    
    print(f"\n📊 Results: {working_count}/{total_count} strategies working")
    
    if working_count > 0:
        print("\n🎉 You're ready to run the full pipeline!")
        print("   Next step: python ai_text_detection_training_FIXED.py")
    else:
        print("\n⚠️  Fix the compatibility issues first (see recommendations above)")
    
    print("\n" + "=" * 70 + "\n")

if __name__ == "__main__":
    main()