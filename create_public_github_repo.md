# Uploading

After running validation and getting the real `results.json`:

```bash
git init
git add .
git commit -m "add solution"
```

Create a public GitHub repo and push:

```bash
git branch -M main
git remote add origin <YOUR_REPO_URL>
git push -u origin main
```

Before submitting, check that these files are visible in the public repo:

```text
SOLUTION.md
results.json
zo_optimizer.py
head_init.py
augmentation.py
train_data.py
```
