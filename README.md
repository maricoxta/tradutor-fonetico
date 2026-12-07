# Tradutor Fonético 🇧🇷 → 🇺🇸

Traduz português para inglês **enquanto você digita ou fala** e mostra como pronunciar:

| Português | Inglês | IPA | Como se lê |
|---|---|---|---|
| Onde fica o banheiro? | Where is the bathroom? | /wɛɹ ɪz ðə ˈbæˌθɹum/ | uér íz dha BÉ-thrúm |
| água | water | /ˈwɔtɚ/ | UÓ-ter |

Custo de operação: **zero** (Azure Translator F0 + Render free + CMUdict offline + voz do navegador).

## Arquitetura

```mermaid
flowchart LR
    U[Navegador<br/>texto ou voz] -->|POST /api/translate| A[FastAPI]
    A --> C{Cache LRU}
    C -->|miss| AZ[Azure Translator<br/>tradução + alinhamento]
    AZ -. falhou ou sem chave .-> MM[MyMemory<br/>reserva gratuita]
    A --> P[Fonética offline<br/>CMUdict → sílabas → IPA + aportuguesado]
    A -->|JSON| U
    U -->|Web Speech API| V[(voz: microfone e áudio)]
```

**Decisões de engenharia**

- **Tradução por API, fonética offline.** A tradução precisa de um modelo grande, então vai para uma API. Já a fonética é uma *consulta a um dicionário* (CMUdict, 126 mil palavras): determinística, gratuita, sem latência de rede e testável com casos fixos.
- **Provedores atrás de uma interface (`Translator`).** Azure, MyMemory, fallback e cache são peças que se encaixam (padrão *decorator*). Trocar de provedor não mexe no resto do app.
- **Alinhamento palavra a palavra.** O Azure devolve quais caracteres do português geraram quais do inglês (`includeAlignment`); é isso que monta a tabela "palavra por palavra".
- **Proteção da cota gratuita.** Cache LRU (o mesmo texto não é traduzido duas vezes) e limite de requisições por IP.
- **Voz sem custo.** Reconhecimento (`SpeechRecognition`) e síntese (`speechSynthesis`) usam as APIs do próprio navegador.

## Um pouco sobre APIs (o que acontece numa tradução)

1. O navegador envia uma **requisição HTTP POST** para o nosso backend com o corpo `{"text": "Bom dia"}`.
2. O backend repassa o texto para o Azure, junto com a **chave** (cabeçalho `Ocp-Apim-Subscription-Key`). A chave é a senha que diz ao Azure qual conta usar e cobrar; por isso ela fica **só no servidor**, numa variável de ambiente, e nunca no navegador nem no Git.
3. O Azure responde com JSON: `[{"translations": [{"text": "Good morning", "alignment": {"proj": "0:2-0:3 4:6-5:11"}}]}]`.
4. O backend junta a fonética e devolve um JSON próprio. O **código de status** HTTP diz o que aconteceu: `200` ok, `422` entrada inválida, `429` muitas requisições, `502` o provedor falhou.

Com o app rodando, a documentação interativa da API fica em **`/docs`**, onde dá para testar cada endpoint pelo navegador.

### Contrato

`POST /api/translate`

```json
{ "text": "Bom dia" }
```

Resposta:

```json
{
  "source": "Bom dia",
  "translation": "Good morning",
  "provider": "azure",
  "ipa": "ɡʊd ˈmɔɹnɪŋ",
  "pron": "gúd MÓR-ning",
  "words": [
    { "en": "Good", "pt": "Bom", "ipa": "ɡʊd", "pron": "gúd" },
    { "en": "morning", "pt": "dia", "ipa": "ˈmɔɹnɪŋ", "pron": "MÓR-ning" }
  ],
  "unknown": []
}
```

## Como ler a pronúncia aportuguesada

MAIÚSCULAS = sílaba tônica · **rr** = h do inglês (*house*) · **r** = r do inglês, com a língua enrolada · **th** = θ (*think*) · **dh** = ð (*this*) · **ch** = como em "chá" · **tch** = como em "tchau".

O caminho é: fonemas ARPAbet do CMUdict → divisão em sílabas (princípio do ataque máximo) → regras de conversão para IPA e para a grafia em português (`app/phonetics.py`).

## Rodando localmente

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # opcional: coloque a chave do Azure
uvicorn app.main:app --reload --env-file .env
```

Abra http://localhost:8000. Sem chave do Azure, o app usa a MyMemory automaticamente.

Testes:

```bash
pytest -q
```

## Configuração

| Variável | Obrigatória | Descrição |
|---|---|---|
| `AZURE_TRANSLATOR_KEY` | não | Chave do recurso Translator. Sem ela, usa a MyMemory. |
| `AZURE_TRANSLATOR_REGION` | com a chave | Região do recurso (ex.: `brazilsouth`). |
| `AZURE_TRANSLATOR_ENDPOINT` | não | Padrão: `https://api.cognitive.microsofttranslator.com` |
| `MYMEMORY_EMAIL` | recomendada sem Azure | E-mail enviado à MyMemory: a cota passa a ser sua (50 mil caracteres/dia) em vez de por IP. Sem ele, em hospedagens com IP compartilhado como o Render, a cota costuma estar esgotada (erro 429). |
| `RATE_LIMIT_PER_MINUTE` | não | Requisições por IP por minuto (padrão 30). |

### Criando o Azure Translator gratuito

1. No portal Azure, crie um recurso **Translator** com o tipo de preço **Free F0** (2 milhões de caracteres/mês).
2. Em **Keys and Endpoint**, copie a **KEY 1** e a **Location/Region**.

### Deploy no Render

1. No Render, escolha **New → Blueprint** e conecte este repositório; o `render.yaml` cria o serviço.
2. Preencha `AZURE_TRANSLATOR_KEY` e `AZURE_TRANSLATOR_REGION` quando o Render pedir.

O plano gratuito "dorme" depois de 15 min sem uso; a primeira visita depois disso leva uns 30 s.

## Estrutura

```
app/
  main.py          # FastAPI: endpoints, validação, limite por IP, montagem da resposta
  translators.py   # Azure, MyMemory, fallback e cache
  phonetics.py     # CMUdict → sílabas → IPA e pronúncia aportuguesada
  static/index.html
tests/             # pytest: fonética, provedores (HTTP simulado) e API
render.yaml        # deploy
.github/workflows/ci.yml
```

## Limitações e próximos passos

- Palavras fora do CMUdict (nomes, gírias) ficam sem fonética e aparecem em `unknown`. Próximo passo: um modelo *grapheme-to-phoneme* (ex.: `g2p_en`) como reserva.
- O cache e o limite por IP ficam em memória, ou seja, valem para uma instância só. Para escalar: Redis.
- O reconhecimento de voz depende do navegador (funciona bem no Chrome e no Edge).
- Monitoramento das traduções (volume, latência, provedor usado) com logs estruturados seria um bom passo seguinte.

## Créditos

- [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) (licença BSD), via o pacote `cmudict`.
- Tradução: [Azure AI Translator](https://learn.microsoft.com/azure/ai-services/translator/) e [MyMemory](https://mymemory.translated.net/).
