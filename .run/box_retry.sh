#!/bin/bash
cd ~/workspace/sana-repo
for i in $(seq 1 60); do
  out=$(ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o ProxyCommand="python3 .run/connect_proxy.py %h %p" -p 30301 root@ssh5.vast.ai 'echo SSH_OK; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"' 2>&1)
  if echo "$out" | grep -q SSH_OK; then
    echo "$out" > .run/box-ssh-ok.txt
    echo "connected attempt $i $(date -u +%FT%TZ)" >> .run/box-ssh-ok.txt
    exit 0
  fi
  sleep 45
done
echo "FAILED $(date -u +%FT%TZ)" > .run/box-ssh-ok.txt
