# LLM HomeLab

Конфигурация инструментов для локального запуска языковых моделей.

- [llama-swap](https://github.com/mostlygeek/llama-swap)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [club-3090](https://github.com/noonghunna/club-3090)
- [QEngine](https://github.com/bpx03/QEngine)
- [Strata](https://github.com/Niko1221/Strata)
- [open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules)
- [gpu-unlock](https://github.com/Zagitta/gpu-unlock)

## Система

- Fedora 44 (NVIDIA Driver 615, CUDA 13.4)
- MSI GeForce RTX 3090 Gaming X Trio 24G - 280W Limit
- Palit GeForce RTX 3090 GamingPro 24G (PCIe 4.0 x16 riser 60 cm) - 280W Limit
- AMD Ryzen 7 3800X
- GIGABYTE X570 AORUS PRO
- 4x16 GB DDR4-3200 G.SKILL F4-3200C16S-16GVK
- 1 TB Samsung SSD 980 PRO
- 2 TB Samsung SSD 990 PRO
- Fractal Design Define R6
- Corsair RM850i

## Команды

### Ограничение мощности GPU

```shell
sudo nano /etc/systemd/system/nvidia-powerlimit.service
```

```ini
[Unit]
Description=Set NVIDIA Power Limit
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi --power-limit=280
ExecStart=/usr/bin/nvidia-smi -lgc 0,1695
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

```shell
sudo systemctl daemon-reload
sudo systemctl enable --now nvidia-powerlimit
```

### Настройка RGB

```shell
sudo nano /etc/systemd/system/openrgb.service
```

```ini
Description=OpenRGB Profile
After=multi-user.target

[Service]
Type=simple
User=root
ExecStart=/usr/bin/openrgb --server --profile 1.orp

[Install]
WantedBy=multi-user.target
```

```shell
sudo systemctl daemon-reload
sudo systemctl enable --now openrgb.service
```

### Загрузка-обновление-сборка образов и запуск всех контейнеров

1. Запустить

    ```shell
    ./run.sh
    ```

### Загрузка моделей

1. Скопировать .envrc

    ```shell
    cp .envrc.example .envrc
    ```

2. Указать токен [Hugging Face](https://huggingface.co/settings/tokens) в переменной `HF_TOKEN` в файле .envrc
3. Разрешить чтение .envrc

    ```shell
    direnv allow
    ```

4. Указать ссылку на модель в переменной URL в файле download_models.sh
5. Запустить

    ```shell
    ./download_models.sh
    ```
