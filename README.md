# Tradutor de LIBRAS

Aplicativo desktop em Python que reconhece o **alfabeto manual da LIBRAS** pela webcam, forma palavras e frases e lê o texto em voz alta em português do Brasil.

Quem treina o reconhecimento é você: escolha uma letra, faça o sinal em frente à câmera e o programa grava as amostras. Depois de instalado, tudo roda no seu computador, sem internet.

## Como usar no Windows

Você precisa de uma webcam e do [Python 3.12](https://www.python.org/downloads/release/python-31210/) (64 bits), instalado com a opção **Add python.exe to PATH** marcada.

1. Baixe o projeto em **Code → Download ZIP** e extraia em uma pasta de caminho curto, como `C:\tradutor-libras`.
2. Dê dois cliques em `1 - Instalar.bat` (só na primeira vez; precisa de internet).
3. Dê dois cliques em `2 - Abrir Tradutor.bat`.
4. Clique em **Configurar e Treinar Sinais** e ensine pelo menos duas letras antes de traduzir.

O passo a passo completo está em [COMO USAR.txt](COMO%20USAR.txt).

## macOS e Linux

```bash
cd libras_tradutor
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

No Linux, a voz também precisa do `espeak-ng` (`sudo apt install espeak-ng`).

## Tecnologias

OpenCV, MediaPipe, scikit-learn, PySide6, pyttsx3 e SQLite.

A [documentação técnica](libras_tradutor/README.md) explica o funcionamento, os ajustes e a solução de problemas.

## Privacidade

As amostras, o histórico de frases e o modelo treinado ficam em `libras_tradutor/data/`, no seu computador. Essa pasta não é enviada ao GitHub.
