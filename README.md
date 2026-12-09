# Tradutor Fonético 🇧🇷 ⇄ 🇺🇸

**🔗 Demo: https://tradutor-fonetico.vercel.app**

Traduz entre português e inglês, **nos dois sentidos, enquanto você digita ou fala**, e mostra como pronunciar o inglês. No modo inglês → português, você recebe a tradução e, logo abaixo, o seu texto em inglês com IPA, "como se lê" e a tabela palavra por palavra. A fonética é sempre do inglês, que é o idioma que se quer aprender a falar.

![Tela do Tradutor Fonético traduzindo "eu faria isso dar certo" para "I would make this work", com IPA, pronúncia aportuguesada e o diagnóstico "Groq · servidor 1,1 s"](docs/screenshot.png)

| Português | Inglês | IPA | Como se lê |
|---|---|---|---|
| Onde fica o banheiro? | Where is the bathroom? | /wɛɹ ɪz ðə ˈbæˌθɹum/ | uér íz dha BÉ-thrúm |
| água | water | /ˈwɔtɚ/ | UÓ-ter |

Custo de operação: **zero** (Groq e Gemini free tier + Vercel Hobby + CMUdict offline + voz do navegador).

## Arquitetura

```mermaid
flowchart LR
    U[Navegador<br/>texto ou voz] -->|página| CDN[CDN da Vercel<br/>index.html]
    U -->|POST /api/translate| A[FastAPI<br/>função serverless]
    A --> C{Cache LRU}
    C -->|miss| GQ[Groq · gpt-oss-120b<br/>tradução + alinhamento]
    GQ -. falhou .-> GR[Groq · 2º modelo<br/>gpt-oss-20b]
    GR -. falhou ou sem chave .-> G[Gemini API]
    G -. falhou ou sem chave .-> MM[MyMemory<br/>reserva sem chave]
    A --> P[Fonética offline<br/>CMUdict → sílabas → IPA + aportuguesado]
    A -->|JSON| U
    U -->|Web Speech API| V[(voz: microfone e áudio)]
```

**Decisões de engenharia**

- **Tradução por API, fonética offline.** A tradução precisa de um modelo grande, então vai para uma API. Já a fonética é uma *consulta a um dicionário* (CMUdict, 126 mil palavras): determinística, gratuita, sem latência de rede e testável com casos fixos.
- **Provedores atrás de uma interface (`Translator`).** Groq, Gemini, MyMemory, fallback e cache são peças que se encaixam (padrão *decorator*). A cadeia é montada conforme as chaves configuradas, e trocar de provedor não mexe no resto do app.
- **Provedor escolhido por dados.** Cada chamada registra a latência no log (`Groq: <modelo> em 0.4 s`). Com o Gemini gratuito, as traduções levavam de 2 a 7 s, lento demais para um tradutor ao vivo; por isso o Groq virou o principal e o Gemini, a reserva.
- **Modelo descoberto, não fixado.** Sem `GROQ_MODEL`/`GEMINI_MODEL`, o app lista os modelos que a chave pode usar e escolhe um: no Groq, "versatile" > "instant" > o **maior** modelo de uma família conhecida (llama, gpt-oss, qwen...); no Gemini, um "flash" estável. Duas lições vieram daqui. Modelo pequeno é rápido mas erra frases simples ("você pode agora?" → "can you now?"). E ordem alfabética não é ordem de tamanho: "gpt-oss-20b" vem depois de "gpt-oss-120b", e o app chegou a escolher o menor. Hoje o desempate é numérico, pelo número de parâmetros. Nomes de modelos de IA mudam rápido; fixar um no código é uma quebra agendada.
- **Saída do LLM tratada como dado não confiável.** O texto do usuário vai delimitado e marcado como "só texto a traduzir"; a resposta precisa ser um JSON válido, ou o provedor seguinte da cadeia assume.
- **Alinhamento palavra a palavra.** Os modelos devolvem pares (`["o banheiro", "the bathroom"]`) que o app converte em posições no texto. Palavras em inglês que vêm da mesma expressão ganham o mesmo `group`, e a tabela as mostra juntas ("Onde fica" → "Where is"): tradução não é palavra por palavra.
- **Um contrato, dois sentidos.** O pedido leva `direction` (`pt-en` ou `en-pt`). Os provedores recebem o sentido; a montagem da resposta só decide qual lado do alinhamento é o inglês. Assim a fonética, o agrupamento e a tabela funcionam igual nos dois sentidos, sem código duplicado. O cache separa os sentidos ("no" em português não é "no" em inglês).
- **Proteção da cota gratuita.** Cache LRU (o mesmo texto não é traduzido duas vezes) e limite de requisições por IP.
- **Pausa por limite de uso.** Quando um provedor responde `429`, ele fica em pausa pelo tempo que pediu (`Retry-After`) ou 30 s, e a cadeia vai direto para o próximo. Insistir num provedor no limite só soma segundos de espera.
- **Erro que se explica.** Se tudo falhar, a mensagem diz o motivo de cada provedor ("Groq: limite de uso atingido · Gemini: demorou demais"), sem detalhes técnicos nem dados sensíveis. Um print do site já basta para o diagnóstico.
- **Build reproduzível.** As dependências diretas ficam no `pyproject.toml`; todas as versões, inclusive as indiretas, ficam travadas no `uv.lock`. Isso nasceu de uma quebra real: uma dependência indireta do FastAPI saiu em versão nova e derrubou o CI sem nenhuma mudança no código. O CI usa `uv sync --locked`, e a Vercel instala direto do `uv.lock`: o que roda nos testes é exatamente o que vai para produção.
- **Hospedagem sem "acordar".** O app começou no Render gratuito, que desliga o servidor depois de 15 min sem uso: a primeira visita levava ~50 s. Na Vercel, o FastAPI roda como função serverless (sobe em ~1 s quando está fria) e a página sai da CDN, então abre na hora. Nenhuma linha de código mudou: a Vercel detecta o `app` em `app/main.py`.
- **Voz sem custo.** Reconhecimento (`SpeechRecognition`) e síntese (`speechSynthesis`) usam as APIs do próprio navegador.

## Avaliação da tradução (eval)

Trocar de modelo ou mexer na instrução olhando uma frase por vez é palpite. Por isso o projeto tem um eval: 21 frases coloquiais nos dois sentidos ("tô de boa", "pisou na bola", "break a leg"...) em [`evals/casos.json`](evals/casos.json). Cada frase traz as expressões que contam como acerto e as traduções literais que contam como erro ("stepped on the ball"). A régua é determinística, então cada nota é explicável e reproduzível; um "LLM juiz" avaliaria nuances, mas com nota variável e uma chamada extra por frase. Um teste garante que nenhuma frase do eval aparece na instrução do modelo, para ele não "colar" a resposta.

O eval roda no GitHub Actions, só quando acionado à mão (**Actions → Eval de tradução → Run workflow**), com as chaves nos *secrets* do repositório. Ele testa todos os modelos de conversa da conta do Groq e o Gemini.

Primeira rodada (dez/2026, 17 frases, todos os modelos da conta):

| Modelo | Acertos | Qualidade (acertos/respondidas) | Latência mediana | Pior latência |
|---|---|---|---|---|
| `groq:openai/gpt-oss-120b` ⭐ | **17/17** | 100% | 0,8 s | 1,8 s |
| `groq:openai/gpt-oss-20b` | 16/17 | 100% | 0,6 s | 0,7 s |
| `groq:qwen/qwen3.8-27b` | 16/17 | 100% | 0,3 s | 40,5 s |
| `gemini:gemini-3.5-flash-lite` | 16/17 | 100% | 5,4 s | 12,7 s |
| `groq:allam-2-7b` | 11/17 | 65% | 0,3 s | 1,1 s |

O que os dados mostraram:

- **O modelo em produção (gpt-oss-120b) foi o único sem nenhuma falha**, com latência baixa e estável. A escolha deixou de ser intuição.
- **A reserva mudou por causa do eval.** O Gemini, que era a 2ª opção, levou de 5 a 13 s; o gpt-oss-20b acertou tudo o que respondeu em menos de 1 s. Ele virou a reserva antes do Gemini, com nome próprio na cadeia: o limite de uso do Groq é por modelo, então um `429` no principal não pausa a reserva.
- **Qualidade e confiabilidade são métricas diferentes.** Os três seguintes traduziram certo tudo o que responderam; perderam pontos por erro de infraestrutura: limite de uso (qwen, que esperou 40 s em retentativas), resposta JSON inválida (gpt-oss-20b) e indisponibilidade (Gemini). Num tradutor ao vivo, a pior latência importa tanto quanto a média.
- **A instrução pesa mais que o tamanho do modelo.** Antes da instrução pedir tradução idiomática, o próprio gpt-oss-120b traduzia "hoje não estou disposta" como "today I'm not willing"; depois, todos os modelos razoáveis acertaram.
- **Segunda rodada: casos vindos do uso real.** Usando o site, apareceram "you dropped the ball on me" (para "você pisou na bola comigo"; o natural é "you let me down") e "today I'm good". Esses casos entraram no eval *antes* de mexer na instrução, para medir o antes e o depois. A instrução ganhou regras gerais contra calques (estrutura do português traduzida ao pé da letra), sem citar frases do eval, e foi testada num branch antes de ir para produção. Nas mesmas 19 frases, o gpt-oss-120b foi de 16 para 18 acertos, sem piorar nenhuma; duas frases novas, nunca vistas antes ("você pode contar comigo", "amanhã eu tô livre"), passaram nos dois modelos, sinal de que as regras generalizam. "Pisou na bola comigo" continua errada: limitação conhecida.
- **Uma execução é uma amostra.** Mesmo com temperatura 0, o mesmo modelo respondeu "Leave it to me" numa rodada e "You can leave it to me" na outra. Diferenças de 1 acerto entre rodadas estão dentro do ruído; o que vale é a tendência.
- **A régua também erra.** Na primeira execução, "I've got this" (para "pode deixar que eu resolvo") e "didn't go well" (para "deu ruim") contaram como erro (depois, "é molezinha" também), mas são traduções corretas. Corrigi a régua e recalculei as notas **sobre as mesmas respostas**, sem rodar de novo, para não misturar a mudança da régua com a variação natural do modelo.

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
```

## Configuração

| Variável | Obrigatória | Descrição |
|---|---|---|
| `GROQ_API_KEY` | recomendada | Chave gratuita do [Groq](https://console.groq.com/keys). Provedor principal (o mais rápido). |
| `GROQ_MODEL` | não | Nome exato do modelo. Vazio = escolha automática (ver "Modelo descoberto"). |
| `GROQ_FALLBACK_MODEL` | não | Modelo reserva do Groq, tentado antes do Gemini. Vazio = o 2º melhor da conta; `off` desliga. |
| `GEMINI_API_KEY` | não | Chave gratuita do [Google AI Studio](https://aistudio.google.com/apikey). Reserva do Groq. |
| `GEMINI_MODEL` | não | Nome exato do modelo. Vazio = escolha automática de um "flash" estável. |
| `MYMEMORY_EMAIL` | não | E-mail enviado à MyMemory para ter cota própria (50 mil caracteres/dia). Útil rodando localmente. |
| `RATE_LIMIT_PER_MINUTE` | não | Requisições por IP por minuto (padrão 30). |

### Criando a chave do Groq

1. Entre em https://console.groq.com (dá para usar a conta Google) e abra **API Keys**.
2. Clique em **Create API Key** e copie a chave para `GROQ_API_KEY`.

### Criando a chave do Gemini

1. Entre em https://aistudio.google.com/apikey com uma conta Google e clique em **Create API key**.
2. Copie a chave para `GEMINI_API_KEY` (no `.env` local ou no painel da Vercel).

### Deploy na Vercel

1. Em https://vercel.com/new, importe este repositório. O preset **FastAPI** é detectado sozinho (Python pelo `.python-version`, dependências pelo `uv.lock`).
2. Em **Environment Variables**, cadastre `GROQ_API_KEY` (e, como reserva, `GEMINI_API_KEY`) e clique em **Deploy**. Depois, variáveis ficam em **Settings → Environment Variables** (mudanças valem a partir do próximo deploy).

Cada `push` na `main` gera um deploy novo. Os logs de cada tradução (provedor e tempo, sem o texto) ficam em **Logs** no painel.

## Estrutura

```
app/
  main.py          # FastAPI: endpoints, validação, limite por IP, montagem da resposta
  translators.py   # Groq, Gemini, MyMemory, fallback e cache
  phonetics.py     # CMUdict → sílabas → IPA e pronúncia aportuguesada
  static/index.html
evals/             # eval de tradução: casos.json (frases e régua) e run.py
tests/             # pytest: fonética, provedores (HTTP simulado), API e régua do eval
pyproject.toml     # dependências diretas
uv.lock            # versões travadas de todas as dependências
docs/screenshot.png
.github/workflows/ci.yml    # testes a cada push
.github/workflows/eval.yml  # eval, acionado à mão
```

## Limitações e próximos passos

- Palavras fora do CMUdict (nomes, gírias) ficam sem fonética e aparecem em `unknown`. Próximo passo: um modelo *grapheme-to-phoneme* (ex.: `g2p_en`) como reserva.
- **Aprendizado de observabilidade:** a página mostrava o provedor *configurado* como principal (Groq), não o que *respondeu*. Por um tempo, todas as traduções foram feitas pelo Gemini (lento) sem ninguém perceber: o Groq falhava em silêncio porque os nomes de modelos que o código procurava não existiam mais. Só a linha de diagnóstico com provedor e tempo por tradução revelou isso. Hoje a página mostra quem traduziu de fato, e o log lista os modelos disponíveis.
- **Aprendizado do deploy:** a MyMemory responde `429` para o IP do Render mesmo com e-mail cadastrado. APIs gratuitas sem chave costumam limitar IPs de nuvem, por isso os provedores principais passaram a ser APIs com chave (Gemini, depois Groq). O Render também mostrou o custo do *cold start* de um servidor que dorme, o que motivou a mudança para a Vercel.
- Os planos gratuitos do Groq e do Gemini têm limite de requisições por minuto; o cache, a espera de ~1 s antes de traduzir enquanto se digita e o limite por IP ajudam a ficar dentro dele.
- O cache, o limite por IP e a pausa por `429` ficam em memória, ou seja, valem por instância da função serverless e somem quando ela é desligada. Para um portfólio, é uma troca consciente (zero infraestrutura extra). Para escalar: Redis (ex.: Upstash) compartilhado entre instâncias.
- O reconhecimento de voz depende do navegador (funciona bem no Chrome e no Edge).
- Monitoramento das traduções (volume, latência, provedor usado) com logs estruturados seria um bom passo seguinte.

## Créditos

- [CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) (licença BSD), via o pacote `cmudict`.
- Tradução: [Groq](https://groq.com/), [Gemini API](https://ai.google.dev/gemini-api) e [MyMemory](https://mymemory.translated.net/).
