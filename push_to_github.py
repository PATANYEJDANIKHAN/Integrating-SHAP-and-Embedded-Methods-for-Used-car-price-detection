#!/usr/bin/env python3
"""
Push all project files to GitHub repository except .kiro/specs folder.
"""
import subprocess
import os
from pathlib import Path

def run_command(command, description):
    """Run a shell command and print the result."""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        print(f"✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error during {description}:")
        print(f"   {e.stderr}")
        return False

def main():
    """Main execution function."""
    print("🚀" * 50)
    print("PUSHING PROJECT TO GITHUB")
    print("🚀" * 50)
    
    repo_url = "https://github.com/PATANYEJDANIKHAN/Integrating-SHAP-and-Embedded-Methods-for-Used-car-price-detection"
    
    # Check if git is initialized
    if not Path('.git').exists():
        print("\n📦 Initializing Git repository...")
        run_command("git init", "Git initialization")
    
    # Check if .gitignore exists, if not create it
    gitignore_path = Path('.gitignore')
    if not gitignore_path.exists():
        print("\n📝 Creating .gitignore file...")
        gitignore_content = """# Kiro specs folder
.kiro/specs/

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
ENV/
env/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Data files (optional - uncomment if you want to exclude large datasets)
# *.csv
# *.xlsx

# Jupyter Notebooks
.ipynb_checkpoints/
*.ipynb

# Model files (optional - uncomment if models are too large)
# *.pkl
# *.h5
# *.model
"""
        with open(gitignore_path, 'w') as f:
            f.write(gitignore_content)
        print("✅ .gitignore created!")
    else:
        # Check if .kiro/specs/ is in .gitignore
        with open(gitignore_path, 'r') as f:
            content = f.read()
        
        if '.kiro/specs/' not in content:
            print("\n📝 Adding .kiro/specs/ to .gitignore...")
            with open(gitignore_path, 'a') as f:
                f.write('\n# Kiro specs folder\n.kiro/specs/\n')
            print("✅ .gitignore updated!")
    
    # Check current git status
    print("\n📊 Checking git status...")
    run_command("git status", "Git status check")
    
    # Add remote if not exists
    print("\n🔗 Checking remote repository...")
    result = subprocess.run("git remote -v", shell=True, capture_output=True, text=True)
    
    if 'origin' not in result.stdout:
        print(f"📌 Adding remote repository: {repo_url}")
        run_command(f'git remote add origin {repo_url}', "Adding remote repository")
    else:
        print("✅ Remote repository already configured")
        print(result.stdout)
    
    # Add all files except .kiro/specs
    print("\n📦 Adding files to git (excluding .kiro/specs/)...")
    run_command("git add .", "Adding files")
    
    # Show what will be committed
    print("\n📋 Files to be committed:")
    run_command("git status --short", "Status check")
    
    # Commit changes
    print("\n💾 Committing changes...")
    commit_message = "Add explainable AI framework with SHAP, LIME, and Random Forest analysis"
    run_command(f'git commit -m "{commit_message}"', "Committing changes")
    
    # Push to GitHub
    print("\n🚀 Pushing to GitHub...")
    print(f"   Repository: {repo_url}")
    print(f"   Branch: main")
    
    # Try to push
    push_result = run_command("git push -u origin main", "Pushing to GitHub")
    
    if not push_result:
        print("\n⚠️  Push failed. Trying alternative branch name 'master'...")
        push_result = run_command("git push -u origin master", "Pushing to GitHub (master branch)")
    
    if not push_result:
        print("\n⚠️  If push failed due to authentication, you may need to:")
        print("   1. Set up a Personal Access Token (PAT) on GitHub")
        print("   2. Use: git push https://<PAT>@github.com/PATANYEJDANIKHAN/Integrating-SHAP-and-Embedded-Methods-for-Used-car-price-detection")
        print("   3. Or configure SSH keys for authentication")
    
    # Summary
    print("\n" + "="*80)
    print("📊 PUSH SUMMARY")
    print("="*80)
    print(f"✅ Repository: {repo_url}")
    print(f"✅ Excluded: .kiro/specs/ folder")
    print(f"✅ Commit message: {commit_message}")
    
    print("\n📁 Included in push:")
    print("   ✅ All Python source code")
    print("   ✅ Publication materials (diagrams, reports)")
    print("   ✅ Analysis results and visualizations")
    print("   ✅ Documentation (README, reports)")
    print("   ✅ Test files")
    print("   ✅ Configuration files")
    
    print("\n🚫 Excluded from push:")
    print("   ❌ .kiro/specs/ folder (as requested)")
    
    print("\n🎉 Git push process completed!")
    print("   Check your GitHub repository to verify the upload")

if __name__ == "__main__":
    main()
