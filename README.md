# Tradutor Fonético 🇧🇷 ⇄ 🇺🇸

**🔗 Demo: https://tradutor-fonetico.onrender.com** (plano gratuito: a primeira visita pode levar ~1 min para o servidor acordar)

Traduz entre português e inglês, **nos dois sentidos, enquanto você digita ou fala**, e mostra como pronunciar o inglês. No modo inglês → português, você recebe a tradução e, logo abaixo, o seu texto em inglês com IPA, "como se lê" e a tabela palavra por palavra. A fonética é sempre do inglês, que é o idioma que se quer aprender a falar.

![Tela do Tradutor Fonético traduzindo "Onde fica o banheiro?" com IPA, pronúncia aportuguesada e tabela palavra por palavra](docs/screenshot.png)

| Português | Inglês | IPA | Como se lê |
|---|---|---|---|
| Onde fica o banheiro? | Where is the bathroom? | /wɛɹ ɪz ðə ˈbæˌθɹum/ | uér íz dha BÉ-thrúm |
| água | water | /ˈwɔtɚ/ | UÓ-ter |

Custo de operação: **zero** (Groq e Gemini free tier + Render free + CMUdict offline + voz do navegador).

## Arquitetura

```mermaid
flowchart LR
    U[Navegador<br/>texto ou voz] -->|POST /api/translate| A[FastAPI]
    A --> C{Cache LRU}
    C -->|miss| GQ[Groq<br/>tradução + alinhamento]
    GQ -. falhou ou sem chave .-> G[Gemini API]
    G -. falhou ou sem chave .-> MM[MyMemory<br/>reserva sem chave]
    A --> P[Fonética offline<br/>CMUdict → sílabas → IPA + aportuguesado]
    A -->|JSON| U
    U -->|Web Speech API| V[(voz: microfone e áudio)]
```

**Decisões de engenharia**

- **Tradução por API, fonética offline.** A tradução precisa de um modelo grande, então vai para uma API. Já a fonética é uma *consulta a um dicionário* (CMUdict, 126 mil palavras): determinística, gratuita, sem latência de rede e testável com casos fixos.
- **Provedores atrás de uma interface (`Translator`).** Groq, Gemini, MyMemory, fallback e cache são peças que se encaixam (padrão *decorator*). A cadeia é montada conforme as chaves configuradas, e trocar de provedor não mexe no resto do app.
- **Provedor escolhido por dados.** Cada chamada registra a latência no log (`Groq: <modelo> em 0.4 s`). Com o Gemini gratuito, as traduções levavam de 2 a 7 s, lento demais para um tradutor ao vivo; por isso o Groq virou o principal e o Gemini, a reserva.
- **Modelo descoberto, não fixado.** Sem `GROQ_MODEL`/`GEMINI_MODEL`, o app lista os modelos que a chave pode usar e escolhe um ("versatile" no Groq, "flash" no Gemini). No Groq, a escolha começou pelo modelo menor ("instant"), o mais rápido, mas ele errava frases simples ("você pode agora?" → "can you now?"); o "versatile" traduz bem melhor e continua rápido. Nomes de modelos de IA mudam rápido; fixar um no código é uma quebra agendada.
- **Saída do LLM tratada como dado não confiável.** O texto do usuário vai delimitado e marcado como "só texto a traduzir"; a resposta precisa ser um JSON válido, ou o provedor seguinte da cadeia assume.
- **Alinhamento palavra a palavra.** Os modelos devolvem pares (`["o banheiro", "the bathroom"]`) que o app converte em posições no texto. Palavras em inglês que vêm da mesma expressão ganham o mesmo `group`, e a tabela as mostra juntas ("Onde fica" → "Where is"): tradução não é palavra por palavra.
- **Um contrato, dois sentidos.** O pedido leva `direction` (`pt-en` ou `en-pt`). Os provedores recebem o sentido; a montagem da resposta só decide qual lado do alinhamento é o inglês. Assim a fonética, o agrupamento e a tabela funcionam igual nos dois sentidos, sem código duplicado. O cache separa os sentidos ("no" em português não é "no" em inglês).
- **Proteção da cota gratuita.** Cache LRU (o mesmo texto não é traduzido duas vezes) e limite de requisições por IP.
- **Pausa por limite de uso.** Quando um provedor responde `429`, ele fica em pausa pelo tempo que pediu (`Retry-After`) ou 30 s, e a cadeia vai direto para o próximo. Insistir num provedor no limite só soma segundos de espera.
- **Erro que se explica.** Se tudo falhar, a mensagem diz o motivo de cada provedor ("Groq: limite de uso atingido · Gemini: demorou demais"), sem detalhes técnicos nem dados sensíveis. Um print do site já basta para o diagnóstico.
- **Build reproduzível.** As dependências diretas ficam no `pyproject.toml`; todas as versões, inclusive as indiretas, ficam travadas no `uv.lock`. Isso nasceu de uma quebra real: uma dependência indireta do FastAPI saiu em versão nova e derrubou o CI sem nenhuma mudança no código. O CI usa `uv sync --locked` e confere se o `requirements.txt` (usado pelo Render) foi gerado a partir do lock.
- **Voz sem custo.** Reconhecimento (`SpeechRecognition`) e síntese (`speechSynthesis`) usam as APIs do próprio navegador.

## Um pouco sobre APIs (o que acontece numa tradução)

1. O navegador envia uma **requisição HTTP POST** para o nosso backend com o corpo `{"text": "Bom dia"}`.
2. O backend repassa o texto para o Groq, junto com a **chave** (cabeçalho `Authorization: Bearer ...`). A chave é a senha que diz ao provedor qual conta usar; por isso ela fica **só no servidor**, numa variável de ambiente, e nunca no navegador, na URL ou no Git.
3. O Groq responde com JSON, e dentro dele vem o texto gerado pelo modelo, que também é um JSON: `{"translation": "Good morning", "pairs": [["Bom", "Good"], ["dia", "morning"]]}`.
4. O backend junta a fonética e devolve um JSON próprio. O **código de status** HTTP diz o que aconteceu: `200` ok, `422` entrada inválida, `429` muitas requisições, `502` o provedor falhou.

Com o app rodando, a documentação interativa da API fica em **`/docs`**, onde dá para testar cada endpoint pelo navegador.

### Contrato

`POST /api/translate`

```json
{ "text": "Bom dia", "direction": "pt-en" }
```

`direction` é opcional (padrão `pt-en`). Com `"en-pt"`, o texto é em inglês e `translation` vem em português; `english`, `ipa`, `pron` e `words` continuam sendo do inglês.

Resposta:

```json
{
  "source": "Bom dia",
  "translation": "Good morning",
  "direction": "pt-en",
  "english": "Good morning",
  "provider": "groq",
  "ipa": "ɡʊd ˈmɔɹnɪŋ",
  "pron": "gúd MÓR-ning",
  "words": [
    { "en": "Good", "pt": "Bom", "ipa": "ɡʊd", "pron": "gúd", "group": 0 },
    { "en": "morning", "pt": "dia", "ipa": "ˈmɔɹnɪŋ", "pron": "MÓR-ning", "group": 1 }
  ],
  "unknown": []
}
```

## Como ler a pronúncia aportuguesada

MAIÚSCULAS = sílaba tônica · **rr** = h do inglês (*house*) · **r** = r do inglês, com a língua enrolada · **th** = θ (*think*) · **dh** = ð (*this*) · **ch** = como em "chá" · **tch** = como em "tchau".

O caminho é: fonemas ARPAbet do CMUdict → divisão em sílabas (princípio do ataque máximo) → regras de conversão para IPA e para a grafia em português (`app/phonetics.py`).

## Rodando localmente

Requer o [uv](https://docs.astral.sh/uv/) (gerenciador de pacotes e ambientes Python).

```bash
uv sync                       # cria o .venv com as versões exatas do uv.lock
cp .env.example .env          # opcional: coloque a chave do Gemini
uv run uvicorn app.main:app --reload --env-file .env
```

Abra http://localhost:8000. Sem chave, o app usa a MyMemory automaticamente (funciona localmente; ela bloqueia IPs de nuvem).

Testes:

```bash
uv run pytest -q
```

Para adicionar ou atualizar uma dependência:

```bash
uv add nome-do-pacote         # ou: uv lock --upgrade-package nome-do-pacote
scripts/export-requirements.sh
```

## Configuração

| Variável | Obrigatória | Descrição |
|---|---|---|
| `GROQ_API_KEY` | recomendada | Chave gratuita do [Groq](https://console.groq.com/keys). Provedor principal (o mais rápido). |
| `GROQ_MODEL` | não | Nome exato do modelo. Vazio = escolha automática de um modelo "instant". |
| `GEMINI_API_KEY` | não | Chave gratuita do [Google AI Studio](https://aistudio.google.com/apikey). Reserva do Groq. |
| `GEMINI_MODEL` | não | Nome exato do modelo. Vazio = escolha automática de um "flash" estável. |
| `MYMEMORY_EMAIL` | não | E-mail enviado à MyMemory para ter cota própria (50 mil caracteres/dia). Útil rodando localmente. |
| `RATE_LIMIT_PER_MINUTE` | não | Requisições por IP por minuto (padrão 30). |

### Criando a chave do Groq

1. Entre em https://console.groq.com (dá para usar a conta Google) e abra **API Keys**.
2. Clique em **Create API Key** e copie a chave para `GROQ_API_KEY`.

### Criando a chave do Gemini

1. Entre em https://aistudio.google.com/apikey com uma conta Google e clique em **Create API key**.
2. Copie a chave para `GEMINI_API_KEY` (no `.env` local ou no painel do Render).

### Deploy no Render

1. No Render, escolha **New → Blueprint** e conecte este repositório; o `render.yaml` cria o serviço.
2. Preencha `GROQ_API_KEY` (e, se quiser uma reserva, `GEMINI_API_KEY`) quando o Render pedir. Variáveis novas num serviço que já existe são cadastradas em **Environment**.

O plano gratuito "dorme" depois de 15 min sem uso; a primeira visita depois disso leva uns 30 s.

## Estrutura

```
app/
  main.py          # FastAPI: endpoints, validação, limite por IP, montagem da resposta
  translators.py   # Groq, Gemini, MyMemory, fallback e cache
  phonetics.py     # CMUdict → sílabas → IPA e pronúncia aportuguesada
  static/index.html
tests/             # pytest: fonética, provedores (HTTP simulado) e API
pyproject.toml     # dependências diretas
uv.lock            # versões travadas de todas as dependências
requirements.txt   # gerado do uv.lock, para o Render
scripts/export-requirements.sh
docs/screenshot.png
render.yaml        # deploy
.github/workflows/ci.yml
```

## Limitações e próximos passos

- Palavras fora do CMUdict (nomes, gírias) ficam sem fonética e aparecem em `unknown`. Próximo passo: um modelo *grapheme-to-phoneme* (ex.: `g2p_en`) como reserva.
- **Aprendizado de observabilidade:** a página mostrava o provedor *configurado* como principal (Groq), não o que *respondeu*. Por um tempo, todas as traduções foram feitas pelo Gemini (lento) sem ninguém perceber: o Groq falhava em silêncio porque os nomes de modelos que o código procurava não existiam mais. Só a linha de diagnóstico com provedor e tempo por tradução revelou isso. Hoje a página mostra quem traduziu de fato, e o log lista os modelos disponíveis.
- **Aprendizado do deploy:** a MyMemory responde `429` para o IP do Render mesmo com e-mail cadastrado. APIs gratuitas sem chave costumam limitar IPs de nuvem, por isso o provedor principal passou a ser o Gemini.
- Os planos gratuitos do Groq e do Gemini têm limite de requisições por minuto; o cache, a espera de ~1 s antes de traduzir enquanto se digita e o limite por IP ajudam a ficar dentro dele.
- O cache e o limite por IP ficam em memória, ou seja, valem para uma instância só. Para escalar: Redis.
- O reconhecimento de voz depende do navegador (funciona bem no Chrome e no Edge).
- Monitoramento das traduções (volume, latência, provedor usado) com logs estruturados seria um bom passo seguinte.

## Créditos

- [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) (licença BSD), via o pacote `cmudict`.
- Tradução: [Groq](https://groq.com/), [Gemini API](https://ai.google.dev/gemini-api) e [MyMemory](https://mymemory.translated.net/).
