# Como publicar este repositório no GitHub

Passo a passo do que fazer depois de baixar o `.zip` do projeto.

---

## Pré-requisitos

- Conta no GitHub (https://github.com)
- Git instalado (https://git-scm.com/download/win para Windows)
- Verifique no terminal: `git --version`

---

## Passo 1 — Criar o repositório no GitHub

1. Acesse https://github.com e faça login.
2. Clique no botão verde **"New"** (canto superior direito) ou vá em https://github.com/new.
3. Preencha:
   - **Repository name:** `edm-benchmark` (ou outro nome de sua preferência)
   - **Description:** "Reproducible code for: Quantifying the error of constant thermophysical properties in classical thermal models for die-sinking EDM (Lira & Lins 2026, IJAMT)"
   - **Public** (selecionado — para que reviewers do journal possam acessar)
   - **NÃO marque** "Add a README file", "Add .gitignore", nem "Choose a license" (já temos os 3 no projeto)
4. Clique em **"Create repository"**.

GitHub vai mostrar uma página com instruções. Ignore — siga as minhas abaixo.

---

## Passo 2 — Subir o código (no terminal/cmd do Windows)

Abra o terminal (cmd, PowerShell ou Git Bash), navegue até a pasta `edm-paper` e rode:

```bash
cd C:\caminho\para\edm-paper

git init
git branch -M main
git add .
git commit -m "Initial commit: EDM thermal model benchmark code"
git remote add origin https://github.com/SEU_USUARIO/edm-benchmark.git
git push -u origin main
```

**Substitua `SEU_USUARIO`** pelo seu nome de usuário do GitHub.

Na primeira vez, o Git vai pedir suas credenciais. Use:
- **Username:** seu nome de usuário do GitHub
- **Password:** um *Personal Access Token* (NÃO sua senha do GitHub)

Para gerar o token: https://github.com/settings/tokens → Generate new token (classic) → marque o escopo `repo` → copie o token e use como senha.

---

## Passo 3 — Verificar

Acesse https://github.com/SEU_USUARIO/edm-benchmark e confira se:
- O README aparece bonito na página inicial
- A pasta `notebooks/`, `models/`, `data/`, `results/` estão lá
- O LICENSE aparece como "MIT" no canto direito

---

## Passo 4 (opcional, mas recomendado) — Conectar ao Zenodo para gerar DOI

Um DOI permanente é o padrão acadêmico para citar código publicamente.

1. Acesse https://zenodo.org e faça login com sua conta GitHub.
2. Vá em "GitHub" no menu (https://zenodo.org/account/settings/github/).
3. Encontre o repositório `edm-benchmark` na lista e ative o toggle (ON).
4. Volte ao GitHub e crie uma "Release":
   - No repositório, clique em "Releases" → "Create a new release"
   - Tag version: `v1.0.0`
   - Release title: `EDM thermal model benchmark — v1.0.0 (paper submission)`
   - Descrição: "Reproducible code accompanying the paper submission to IJAMT."
   - Clique em "Publish release"
5. O Zenodo vai automaticamente criar um DOI. Acesse https://zenodo.org/account/settings/github/ para vê-lo.
6. Adicione o DOI ao README do GitHub (no topo).

---

## Passo 5 — Citar o repositório no paper

Adicione na Seção 4.1 (Solver implementation) ou nas Conclusões:

```latex
The complete source code is openly available at
\url{https://github.com/SEU_USUARIO/edm-benchmark}
(archived at Zenodo, DOI: 10.5281/zenodo.XXXXXXX).
```

---

## Comandos Git úteis para depois

Para subir alterações futuras:

```bash
git add .
git commit -m "Descrição da alteração"
git push
```

Para ver o status:

```bash
git status
```

Para clonar em outro computador:

```bash
git clone https://github.com/SEU_USUARIO/edm-benchmark.git
```

---

## Em caso de problema

- **"Authentication failed":** Use Personal Access Token, não a senha.
- **"Permission denied":** Verifique se está logado no GitHub via Git Credential Manager.
- **"fatal: remote origin already exists":** Rode `git remote remove origin` antes do `git remote add`.
- Em último caso, delete a pasta `.git/` na sua máquina local e recomece o Passo 2.

Boa sorte!
