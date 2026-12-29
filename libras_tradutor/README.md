# Tradutor de LIBRAS — Alfabeto Manual

Aplicativo desktop em Python que reconhece o **alfabeto manual da LIBRAS** pela webcam,
forma palavras e frases e lê o texto em voz alta (português do Brasil).

O reconhecimento é **treinado pelo próprio usuário**: você escolhe uma letra, faz o
gesto em frente à câmera e o sistema grava várias amostras. Qualquer gesto pode ser
associado a qualquer letra (ou até a uma palavra inteira).

Tudo roda **localmente e offline** (a única exceção está em [Primeira execução](#primeira-execução)).

> **Não é programador?** Use o guia **`COMO USAR.txt`** na pasta acima desta e os
> atalhos **`1 - Instalar.bat`** (uma vez) e **`2 - Abrir Tradutor.bat`** (sempre).
> Este README é a documentação técnica.

---

## 1. Requisitos

| Item | Versão |
|---|---|
| Windows 10/11, macOS ou Linux | — |
| **Python 3.10, 3.11 ou 3.12** (64 bits) | recomendado: 3.12 |
| Webcam | qualquer uma |
| Voz em português (para o áudio) | já vem no Windows 10/11 em pt-BR ("Maria"/"Daniel") |

> O MediaPipe ainda pode não ter versão para o Python mais recente. Se o `pip install`
> falhar no `mediapipe`, use o Python 3.12.

## 2. Instalação

No Windows (PowerShell), dentro da pasta `libras_tradutor`:

```powershell
# 1) Instale o Python 3.12 em https://www.python.org/downloads/
#    (marque "Add python.exe to PATH" no instalador)

# 2) Crie e ative um ambiente virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3) Instale as dependências
pip install -r requirements.txt
```

Se o PowerShell bloquear o `Activate.ps1`, rode antes:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

> **Importante (Windows):** o PySide6 tem arquivos com caminhos muito longos. Coloque a
> pasta do projeto em um caminho curto, por exemplo `C:\libras_tradutor`. Se aparecer
> o erro *"Could not install packages due to an OSError ... Long Path support"*, mova a
> pasta para um caminho curto, apague a `.venv` e repita os passos 2 e 3 (ou habilite
> "caminhos longos" no Windows).

No macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
(no Linux, para a voz: `sudo apt install espeak-ng`).

## 3. Execução

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

### Primeira execução
Versões recentes do MediaPipe precisam do arquivo `models/hand_landmarker.task`
(~7 MB). **Ele já acompanha o projeto.** Se for apagado, o programa baixa de novo
**uma única vez** ao ligar a câmera. Sem internet, baixe manualmente de
<https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task>
e salve em `models/hand_landmarker.task`.

## 4. Como usar

### 4.1 Ensinar os sinais (obrigatório na primeira vez)
1. Clique em **⚙ Configurar e Treinar Sinais** (a webcam liga sozinha).
2. Na aba **Capturar sinais**, escolha a letra (ex.: `A`).
3. Clique em **● Iniciar captura**, faça o sinal e, durante a captura, **varie levemente**
   a posição: mais perto/longe, um pouco para os lados, girando poucos graus.
4. Repita para as outras letras. Recomendado: **2 ou 3 capturas de 60 amostras por letra**,
   em momentos/iluminações diferentes.
5. Com "Treinar automaticamente" marcado, o modelo é atualizado a cada captura.
   Senão, use **🧠 Treinar modelo agora** na aba **Sinais cadastrados**.

Na aba **Sinais cadastrados** você vê cada letra com o nº de amostras, a **precisão
estimada** (validação cruzada), com qual letra ela mais se confunde, pode visualizar o
esqueleto de cada amostra e **excluir amostras ou o sinal inteiro**.

Letras com movimento em LIBRAS (**H, J, K, X, Z, Ç**): faça o movimento durante toda a
captura — o sistema registra também o deslocamento recente da mão.

**Mão direita e esquerda:** os pontos da mão esquerda são espelhados para o formato da
direita, então um sinal treinado com uma mão tende a funcionar com a outra. Para melhor
resultado, capture com as duas.

### 4.2 Traduzir
1. Clique em **▶ Iniciar câmera** e faça os sinais.
2. O painel mostra: mão detectada (direita/esquerda), a letra atual, a **confiança** e a
   **estabilidade** (barra que enche até a letra ser adicionada).
3. A letra entra no texto quando fica estável. Para repetir a mesma letra (ex.: "SS"),
   **tire a mão da câmera** e faça de novo (ou configure "Repetir letra segurando").
4. Botões: **Espaço (F2)**, **Apagar letra (F3)**, **Limpar texto**, **Salvar no histórico**.
   O campo de texto é editável para correções manuais.
5. **🔊 Reproduzir Áudio (F5)** lê o texto; **■ Parar áudio (Esc)** interrompe; clicar de
   novo reproduz outra vez.
6. O **Histórico** guarda frases (ao limpar/salvar/fechar) e palavras (a cada espaço).
   Duplo clique copia o item para o texto.

## 5. Ajustes (aba "Ajustes")

| Ajuste | Efeito |
|---|---|
| Confiança mínima | abaixo disso a letra não conta (padrão 0,70) |
| Margem entre candidatos | exige que a 1ª letra seja claramente melhor que a 2ª |
| Quadros de estabilidade / janela | quantos quadros precisam concordar (mais = menos erros, mais lento) |
| Repetir letra segurando | 0 = tirar a mão para repetir; > 0 = segurar repete |
| Espaço automático | insere espaço após N segundos sem mão (0 = desligado) |
| Rejeição de desconhecidos | descarta gestos muito diferentes dos cadastrados (0 = desligado) |
| Classificador | Random Forest (padrão), SVM, KNN ou rede neural MLP |
| Câmera / resolução / nº de mãos | troque o índice para usar uma câmera externa |
| Voz / velocidade | escolha a voz instalada e teste |

## 6. Como funciona

```
webcam ─► OpenCV ─► MediaPipe Hands (21 pontos) ─► normalização ─► características ─►
classificador (scikit-learn) ─► filtro de estabilidade ─► texto ─► pyttsx3 (voz)
```

* **Normalização:** origem no punho, escala pelo tamanho da palma, mão esquerda espelhada.
  A orientação é mantida porque diferencia letras.
* **Características (87 valores):** 63 coordenadas + distâncias entre pontas dos dedos +
  flexão de cada dedo + movimento recente (punho, indicador, mínimo).
* **Contra falsos reconhecimentos:** limiar de confiança, margem entre candidatos,
  votação em janela de quadros, rejeição de gestos desconhecidos (distância às amostras
  treinadas) e bloqueio de repetição enquanto a mão continua no mesmo gesto.
* **Voz:** cada leitura roda em um processo separado — por isso "Parar" é imediato.

### Estrutura

| Arquivo | Responsabilidade |
|---|---|
| `main.py` | inicialização, checagem de dependências, tratamento global de erros |
| `config.py` | caminhos, alfabeto e configurações padrão |
| `camera.py` | abrir/ler/liberar a webcam (OpenCV) |
| `hand_detection.py` | MediaPipe (APIs *solutions* e *tasks*), normalização, movimento, desenho |
| `gesture_recognition.py` | características, classificador, filtro de estabilidade |
| `training.py` | captura de amostras e treinamento/avaliação do modelo |
| `text_manager.py` | formação e edição do texto |
| `speech.py` | síntese de voz (pyttsx3) com parada imediata |
| `database.py` | SQLite: amostras, ajustes, histórico, métricas |
| `video_worker.py` | thread de vídeo em tempo real |
| `interface.py` | janela principal |
| `training_ui.py` | janela "Configurar e Treinar Sinais" |
| `widgets.py` | tema visual e componentes reutilizáveis |

Dados gerados (podem ser copiados para backup ou outro computador):
`data/libras.db` (amostras, histórico, ajustes), `data/modelo_libras.joblib` (modelo treinado),
`data/libras.log` (log).

## 7. Problemas comuns

| Sintoma | Solução |
|---|---|
| "Não foi possível abrir a câmera" | feche Teams/Zoom/navegador; em Ajustes troque o índice (0, 1, 2); Windows: Configurações > Privacidade > Câmera > permitir apps da área de trabalho |
| Nada é reconhecido | treine pelo menos 2 letras; veja se o "Modelo" aparece no painel |
| Letra errada com frequência | capture mais amostras dessa letra e da letra com que ela se confunde (aba Sinais) |
| Aparece "?" | gesto diferente do treinado: capture mais variações ou aumente "Rejeição de desconhecidos" |
| Letras demoram a entrar | reduza "Quadros de estabilidade" |
| Voz em inglês | instale a voz pt-BR: Configurações > Hora e idioma > Fala > Adicionar vozes > Português (Brasil); depois escolha em Ajustes > Voz |
| Erro ao instalar `mediapipe` | use Python 3.12 64 bits |
| "Não foi possível carregar o modelo" | atualizou bibliotecas? Clique em "Treinar modelo agora" (as amostras ficam no banco) |

## 8. Evolução futura: palavras e frases em LIBRAS

O projeto já foi organizado para isso:

* O rótulo de um sinal pode ser **uma palavra** (digite-a no campo "Letra / sinal");
  rótulos com mais de uma letra entram no texto como palavra inteira.
* As amostras guardam os **pontos brutos normalizados**, não só as características —
  dá para re-treinar com novos extratores sem capturar tudo de novo.
* Próximo passo natural: gravar **sequências** de quadros (1–2 s) por sinal e trocar o
  classificador por um modelo temporal (LSTM/GRU/Transformer em TensorFlow ou PyTorch),
  incluindo as duas mãos e pontos do rosto/corpo (MediaPipe Holistic), já que muitos
  sinais de LIBRAS usam expressão facial e movimento.
