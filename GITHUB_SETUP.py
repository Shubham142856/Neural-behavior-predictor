#!/usr/bin/env python3
"""
GitHub Setup Instructions - Neural Behavior Predictor Project
Run this to see the commands needed to push to GitHub
"""

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                 NEURAL BEHAVIOR PREDICTOR - GITHUB SETUP                     ║
║                  Upload Your Project to GitHub in 5 Steps                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

📌 PREREQUISITES:
  ✓ Git installed on your machine
  ✓ GitHub account created (github.com)
  ✓ Project cleaned and ready (you just did this!)

================================================================================
STEP 1: CREATE A NEW REPOSITORY ON GITHUB.COM
================================================================================

1. Go to https://github.com/new
2. Fill in:
   • Repository name: neural-behavior-predictor
   • Description: "Unified ML pipeline for user behavior prediction and 
     personalized nudge generation using 5 integrated modules"
   • Choose: Public (everyone can see) or Private (only you)
   • DO NOT initialize with README, .gitignore, or license (we have these)
3. Click "Create repository"
4. You'll see a page with setup instructions

================================================================================
STEP 2: INITIALIZE GIT IN YOUR PROJECT
================================================================================

Open PowerShell and run these commands:

  cd d:\\neural_behaviour_predictor
  git init
  git add .
  git commit -m "Initial commit: Neural Behavior Predictor - Production ready"

✓ This stages all your files locally

================================================================================
STEP 3: CONNECT TO GITHUB REPOSITORY
================================================================================

After creating the GitHub repo, you'll see a URL like:
  https://github.com/YOUR_USERNAME/neural-behavior-predictor.git

Run this command (replace YOUR_USERNAME):

  git remote add origin https://github.com/YOUR_USERNAME/neural-behavior-predictor.git

Verify it worked:

  git remote -v
  
Should show:
  origin  https://github.com/YOUR_USERNAME/neural-behavior-predictor.git (fetch)
  origin  https://github.com/YOUR_USERNAME/neural-behavior-predictor.git (push)

================================================================================
STEP 4: PUSH YOUR CODE TO GITHUB
================================================================================

Push your code to GitHub:

  git branch -M main
  git push -u origin main

This uploads all your code to GitHub!

================================================================================
STEP 5: VERIFY ON GITHUB
================================================================================

1. Open GitHub in your browser: https://github.com/YOUR_USERNAME/neural-behavior-predictor
2. You should see:
   ✓ All your files (README.md, requirements.txt, etc.)
   ✓ Folder structure (core/, data/, models/, etc.)
   ✓ File count and commit message
   ✓ README.md displayed at the bottom

================================================================================
COMPLETE COMMANDS (Copy & Paste)
================================================================================

# 1. Navigate to project
cd d:\\neural_behaviour_predictor

# 2. Initialize git
git init

# 3. Add all files
git add .

# 4. First commit
git commit -m "Initial commit: Neural Behavior Predictor - 5-module unified pipeline"

# 5. Add remote (REPLACE YOUR_USERNAME!)
git remote add origin https://github.com/YOUR_USERNAME/neural-behavior-predictor.git

# 6. Set main branch and push
git branch -M main
git push -u origin main

================================================================================
WHAT'S INCLUDED IN YOUR REPOSITORY
================================================================================

Essential Files:
  ✓ README.md              - Complete project documentation
  ✓ requirements.txt       - Python dependencies
  ✓ .env.example          - Template for API keys (no secrets)
  ✓ unified_pipeline.py    - Main FastAPI application
  ✓ start_server.py        - Server launcher script

Core Modules:
  ✓ core/                  - All 5 ML modules (ready to run)
  ✓ models/                - Pre-trained model files
  ✓ data/                  - Real GA4 dataset + processed splits
  ✓ shared/                - Utilities and schemas
  ✓ modules/               - Development & training code

Configuration:
  ✓ .gitignore            - Prevents committing secrets/data
  ✓ pyrightconfig.json    - Python type checking config
  ✓ .vscode/              - IDE settings

Excluded from Repository:
  ✗ .env                  - Your actual API keys (keep locally only)
  ✗ .venv/                - Virtual environment (users create their own)
  ✗ __pycache__/          - Python cache files
  ✗ demo/test files       - Already removed
  ✗ Large binary models   - Optional: can add via Git LFS

================================================================================
AFTER UPLOADING - SHARING YOUR PROJECT
================================================================================

Your repo URL:
  https://github.com/YOUR_USERNAME/neural-behavior-predictor

Users can clone it with:
  git clone https://github.com/YOUR_USERNAME/neural-behavior-predictor.git

================================================================================
OPTIONAL: ADD GIT CREDENTIALS (Avoid typing password each time)
================================================================================

Option A: Use Personal Access Token (Recommended)

1. Go to https://github.com/settings/tokens
2. Click "Generate new token"
3. Give it: repo, workflow scopes
4. Copy the token
5. Use it instead of password when prompted

Option B: Cache credentials for 15 minutes

  git config credential.helper cache
  git config credential.helper 'cache --timeout=900'  # 15 minutes

================================================================================
FUTURE UPDATES - HOW TO PUSH NEW CHANGES
================================================================================

After making changes locally:

  git add .
  git commit -m "Your commit message"
  git push

That's it! Changes are uploaded to GitHub.

================================================================================
EXAMPLE COMMIT MESSAGES
================================================================================

Good commit messages:
  ✓ "Fix clustering model initialization bug"
  ✓ "Add error handling for offline mode"
  ✓ "Improve sincerity filter accuracy"
  ✓ "Update requirements.txt with new dependencies"
  ✓ "Add comprehensive API documentation"

Bad commit messages:
  ✗ "fixed bug"
  ✗ "update"
  ✗ "test"

================================================================================
TROUBLESHOOTING
================================================================================

❌ "fatal: A git repository already exists"
→ You already have git initialized. That's fine! Skip step 2.

❌ "Permission denied (publickey)"
→ You need to set up SSH keys. Use HTTPS instead:
  git push https://github.com/YOUR_USERNAME/neural-behavior-predictor.git

❌ "rejected - [remote rejected] main -> main"
→ GitHub repo might not be truly empty. Delete it and recreate.

❌ "not a git repository"
→ Make sure you're in d:\\neural_behaviour_predictor directory

================================================================================
NEED HELP?
================================================================================

GitHub Documentation: https://docs.github.com
Git Guide: https://git-scm.com/doc
Markdown Guide: https://guides.github.com/features/mastering-markdown/

================================================================================
YOUR PROJECT IS READY! 🚀
================================================================================

Project Status:
  ✓ All 5 ML modules integrated and tested
  ✓ Real GA4 dataset included (2 GB)
  ✓ API documentation complete
  ✓ Security: API keys in .env (not committed)
  ✓ Tests and demos: Removed for clean repository
  ✓ .gitignore: Properly configured
  ✓ README: Comprehensive documentation

Ready to push to GitHub!
""")
