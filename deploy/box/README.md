# Deploy do Coletor SPTrans na `box` (Armbian)

Arquitetura leve projetada para rodar 24/7 na `box` (`aarch64`, 784 MiB RAM, 9 GB eMMC):
- **`sptrans_collector.py`**: usa apenas biblioteca padrão do Python (~25 MB RAM), coleta `/Posicao` a cada `180s` e grava em `/var/lib/fluxosp/sptrans/YYYY-MM-DD/sptrans_YYYYMMDD_HH.jsonl.gz` (com escrita atômica por membro gzip) + `/var/lib/fluxosp/heartbeat.json`.
- **`sync_gdrive.sh`**: dispara aos `:05` de cada hora via `fluxosp-sync.timer`, envia apenas arquivos **fechados** (horas anteriores) para `gdrive:FluxoSP/raw/sptrans`, sobe `heartbeat.json` e apaga arquivos locais com mais de 3 dias após upload confirmado.

---

## 1. Conectar o Google Drive na `box` (1 vez só)

Como a `box` não tem navegador, gere o token OAuth no seu PC local e cole na `box`:

1. No seu PC local (com `rclone` instalado):
   ```bash
   rclone authorize "drive"
   ```
   Faça login na conta Google com 5 TB e copie o JSON de token exibido no terminal.

2. Na `box`:
   ```bash
   ssh box
   rclone config
   ```
   - `n` (New remote) → nome: **`gdrive`**
   - Storage: **`drive`** (Google Drive)
   - `client_id` / `client_secret`: Enter (em branco)
   - `scope`: **`1`** (Full access)
   - `service_account_file`: Enter
   - `Edit advanced config?`: `n`
   - `Use web browser to automatically authenticate?`: **`n`**
   - Cole o token JSON gerado no passo 1 e confirme (`y`).

3. Teste o sync manualmente:
   ```bash
   ssh box "/opt/fluxosp/sync_gdrive.sh"
   ```

---

## 2. Compartilhar com seus Peers (Somente Leitura)

1. No Google Drive, compartilhe a pasta `FluxoSP/raw/sptrans` com o e-mail do seu parceiro como **Leitor (Viewer)**.
2. No PC de análise (seu ou do parceiro), configure o `rclone` com acesso ao Drive e rode na raiz do repositório:
   ```bash
   # Seu PC (dono da pasta):
   rclone copy gdrive:FluxoSP/raw/sptrans data/raw/sptrans

   # PC do parceiro (pasta compartilhada):
   rclone copy --drive-shared-with-me gdrive:sptrans data/raw/sptrans
   ```
   *(Dica: o parceiro também pode configurar `root_folder_id` com o ID da pasta `FluxoSP/raw/sptrans` no `rclone config` para rodar apenas `rclone copy gdrive_fluxosp: data/raw/sptrans`.)*

---

## 3. Comandos Úteis na `box`

```bash
# Status dos serviços
ssh box "systemctl status fluxosp-collector.service fluxosp-sync.timer --no-pager"

# Logs em tempo real do coletor
ssh box "journalctl -u fluxosp-collector -f"

# Último heartbeat e espaço em disco
ssh box "cat /var/lib/fluxosp/heartbeat.json && df -h /"

# Forçar sync imediato com Google Drive
ssh box "systemctl start fluxosp-sync.service && journalctl -u fluxosp-sync -n 20 --no-pager"
```
