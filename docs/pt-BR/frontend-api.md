# Integração de frontend: `/api/v1`

> API JSON e modelo de hospedagem de interface customizada para construir frontends
> de terceiros contra um servidor `ai-memory`. Adicionado na **v0.6.0** (PR #7).
> Tudo abaixo tem como origem os manipuladores de rotas reais em
> `crates/ai-memory-web/src/routes/api.rs` e as estruturas de resposta em
> `crates/ai-memory-store/src/reader.rs`. Trate esses arquivos como a referência
> canônica se algo aqui sofrer divergência.

## 1. O que é esta superfície (e o que ela não é)

| | O que você pode fazer | O que você não pode fazer |
|---|---|---|
| `/api/v1/*` | Navegar por espaços de trabalho, projetos, páginas; ler o markdown completo da página + frontmatter + links inversos (backlinks); listar as versões armazenadas de uma página e comparar duas delas; buscar (FTS5 global, ou com escopo através do classificador híbrido de `memory_query` com filtros pré-ranking, em um ou vários projetos); ler os grafos de links interprojetos e intraprojeto; listar páginas que declaram vínculos de arquivos em `source_files`; snapshots de "visão geral" agregados; analisar detalhadamente páginas obsoletas / duplicadas / órfãs; listar as sessões de um projeto e ler as observações brutas de uma sessão. | Escrever, excluir, renomear, verificar com lint, consolidar, executar varreduras, gerenciar handoffs. A superfície `/api/v1` **nunca grava uma página da wiki, por construção**: o `crates/ai-memory-web/clippy.toml` proíbe métodos de escrita e destrutivos de `Wiki` em qualquer lugar da crate; assim, adicionar um método desses falha com `cargo clippy -D warnings`. Três rotas gravam outra coisa: `POST /api/v1/assistant/cases/{id}/analyzed` apaga o texto de um caso (4.23), `POST /api/v1/assistant/turns/{turn_id}/feedback` avalia uma resposta (4.23), e `POST` e `DELETE /api/v1/assistant/notices/distinct-projects` guardam a decisão de um administrador (4.22). As outras gravações continuam passando por `/admin/*` (usado pela CLI) ou ferramentas MCP. |
| `--web-ui-dir` | Hospedar qualquer SPA em `/web` (ou `--web-slug`), com a mesma origem da API, sob a mesma autenticação. O navegador `/web` embutido padrão continua como fallback quando a flag estiver ausente. | Hospedar a SPA em uma origem *diferente* sem um proxy reverso. Use hospedagem na mesma origem ou configure CORS deliberadamente (consulte §9). |

## 2. Modelo de autenticação

A navegação web embutida também lê `GET /web/inbox/notifications` (substitua
`/web` pelo ponto de montagem configurado). Ela retorna `pending`, `project_count` e até
cinco `projects`, cada um com `workspace`, `project` e `pending`, filtrados pelo
acesso ao repositório do visualizador. A resposta é protegida e não consome mensagens,
usa `Cache-Control: no-store` e não contém o corpo ou assunto da mensagem.
Links de notificação abrem `/web/inbox?workspace=...&project=...&state=pending`.
O filtro opcional `state` (`pending`, `claimed`, `cancelled`, ou vazio para
todos) é aplicado antes da paginação do histórico, e estados desconhecidos são recusados.
Correspondências recebidas usam `pending` como padrão quando `state` for omitido, e um
`state=` vazio mostra todo o histórico. Mensagens enviadas têm todos os estados como padrão.

As visualizações HTML de projeto e sessão aceitam `calls_q` (uma substring literal de modelo, harness ou
resposta, de no máximo 256 caracteres), `calls_sort=tokens|recent`,
`calls_signal=all|signals` e `calls_offset`. O banco de dados aplica escopo e
propriedade, busca, filtragem de sinais e ordenação antes de selecionar a
página de cinquenta respostas. Os totais e médias de sinais continuam cobrindo todas as respostas autorizadas
naquele escopo. Esses parâmetros de consulta HTML são separados da
paginação de observações e não adicionam capacidade de escrita nem um novo endpoint
em `/api/v1`. O consumo do projeto e da sessão é atualizado a cada dez segundos enquanto estiver visível,
e os controles de busca e o foco permanecem no lugar.

`/api/v1/*` e `/admin/*` são superfícies com autenticação dupla:

- Operadores humanos autenticam-se com `POST /auth/login`. O motor retorna um
  cookie `ai_memory_session` com `HttpOnly`, `SameSite=Strict` mais um cookie
  `ai_memory_csrf` legível. Requisições no navegador usam `credentials: "include"`;
  mutações também copiam o cookie CSRF para `X-CSRF-Token`.
- Clientes máquina enviam `Authorization: Bearer <token>`. O
  `AI_MEMORY_AUTH_TOKEN` estático tem autoridade de root de máquina; chaves de API nativas `aim_`
  são sempre de nível User. Bearers nunca autenticam em `/auth/*`.
- Um Bearer reconhecido tem precedência sobre qualquer credencial de navegador. Um Bearer
  inválido falha de forma fechada em vez de recorrer a fallback. Antes da ativação da autenticação humana,
  a compatibilidade legada com Basic/cookie é avaliada para requisições GET; após
  a ativação, Basic e esquemas desconhecidos não anulam uma sessão web válida.
- `/mcp`, `/identity`, hooks, handoffs e rotas de workstream são exclusivos de máquina. Um cookie
  de sessão web não pode autenticá-los.
- Um cabeçalho `Host` não permitido recebe `403 Forbidden` antes da avaliação de autenticação
  (proteção contra DNS-rebinding).

O shell customizado da SPA e seus ativos estáticos são públicos para que a tela de login possa
carregar. Suas rotas de dados permanecem protegidas. Quando `--web-ui-dir` estiver **ausente**, a
wiki embutida expõe páginas HTML públicas `GET {web_slug}/login` e
`GET {web_slug}/change-password` que chamam os mesmos endpoints `/auth/*`;
GETs navegacionais do navegador para rotas protegidas da wiki redirecionam para lá
em vez de retornarem JSON puro 401/403. `/api/v1` permanece em JSON em ambos os casos.
A wiki embutida também serve `GET {web_slug}/w/{workspace}/{project}/h/{*path}`
(o histórico de versões e diff de uma página, o par em HTML de §4.13) e
`GET {web_slug}/w/{workspace}/{project}/s/{session_id}` (as observações de uma
sessão em ordem de captura, uma página por vez, através dos mesmos leitores,
regra de visibilidade e limites de §4.11 e §4.12; `offset`, `limit` limitados
a `1..=200`, padrão `50`, `at` para pular para a página contendo a posição
com base 1, e `body_max_chars` limitado a `200..=16384`, padrão `4000`, como em
§4.12; uma página que cortou um corpo oferece um link para ela mesma com `16384`). Ambos seguem a mesma regra de leitura por projeto da visualização de página.
A wiki embutida também serve `GET {web_slug}/graph` (o par em HTML de
§4.9: um SVG circular de projetos mais uma tabela de arestas no nível de página) e
`GET {web_slug}/w/{workspace}/{project}/graph` (o par em HTML de §4.9.1).
A wiki embutida também serve a página `GET {web_slug}/pending`, exclusiva de root. Ela
lista propostas pendentes de autoaprimoramento e envia aprovações e rejeições para as
rotas existentes `/admin/pending-writes/*`. Um usuário não root conectado recebe uma
página 403, e não o redirecionamento para mudança de senha. Um navegador com a credencial legada Basic
somente GET vê os comandos `ai-memory pending-writes` de cada proposta no
lugar dos botões, visto que suas requisições POST seriam recusadas. A página `GET {web_slug}/health`,
exclusiva de root, segue a mesma barreira: contadores de hook (aceitos,
descartados, 429), fila do gravador, carretel e diário de recuperação sob o diretório
de dados do servidor, fila de consolidação, estado do embedder e provedor (incluindo
contadores ativos de slots de `llm_scheduler` e um anel limitado de 50 entradas sem conteúdo
`recent_runs` quando tráfego de LLM está configurado ou registrado) e as
checagens com falha do servidor com seus comandos de correção. É apenas HTML, responde
`Cache-Control: private, no-store` e exibe contagens, carimbos de data/hora e rótulos
configurados, nunca o texto de erro do provedor, nomes de escopo ou conteúdo de página.
`GET {web_slug}/search?q=…&workspace=…&project=…&explain=1` é a busca
no projeto: o mesmo classificador híbrido e regra de leitura por projeto de um `/api/v1/search`
com escopo (§4.5), e com `explain=1` um rastreamento de recall (classificações de fluxo por ocorrência,
pontuações brutas, contribuições de RRF, pontuação fundida, autoridade, `trust_weight`, reforço de intenção,
pontuação de rerank, mais tempos por fluxo). `limit` varia de `1..=100`, padrão
`20`; sem um escopo, trata-se da busca FTS5 entre projetos (padrão `50`), cujo
rastreamento é apenas o tempo de FTS. Comece
com:

```http
GET /auth/me
```

Uma resposta autenticada inclui a identidade do operador, o estado da alteração
de senha e as permissões calculadas pelo servidor. Em um servidor de loopback intencionalmente
sem configuração, ela retorna um snapshot anônimo explícito. Quando a autoridade
humana estiver configurada, o login é:

```http
POST /auth/login
Content-Type: application/json

{"username":"alice","password":"…"}
```

`/auth/login` e `/auth/recovery` respondem com 415 a qualquer outro tipo de conteúdo, portanto um
envio de formulário ou uma requisição `text/plain` de outro site não pode alcançá-los.

Não coloque `AI_MEMORY_AUTH_TOKEN`, chaves `aim_`, valores de sessão ou valores de CSRF
no `localStorage`. Antes que qualquer senha humana ou bootstrap concluído exista,
a compatibilidade legada de navegador somente GET pode aceitar o bearer de root via
HTTP Basic, ou um cookie HttpOnly `ai_memory_auth` definido por uma versão anterior; um login
via Basic não define mais esse cookie. A ativação humana desativa
esse caminho imediatamente. Consulte [`docs/users.md`](users.md) para bootstrap, rotação
de senha, recuperação, papéis, expiração de sessão e ciclo de vida de chaves de API.

Clientes máquina podem chamar `GET /identity` com sua chave bearer, mesmo quando a
interface web estiver desativada. Informa apenas o chamador autenticado e a versão do servidor:

```json
{"version":"2.5.2","level":"user","operator":"user:alice","distinguishes_operators":true}
```

`level` é `root`, `user` ou `anonymous`; `operator` é a chave de identidade
qualificada, ou `null` em um servidor não autenticado de usuário único. Cookies de sessão web
não podem autenticar esta rota. Sua resposta usa `Cache-Control: private,
no-store`. Consulte [users.md](users.md) para chaves de máquina e tipos de identidade.

## 3. Modelo de erros

Todos os erros retornam um corpo JSON no formato:

```json
{ "error": "human-readable message" }
```

com um destes status:

| Status | Quando |
|---|---|
| `400 Bad Request` | parâmetros de consulta inválidos, entrada malformada, escopo parcial (espaço de trabalho sem projeto ou vice-versa), escopos em excesso em `POST /search` (>25), id de sessão malformado, `kinds` ou `order` de observações desconhecidos. |
| `401 Unauthorized` | sessão humana ou Bearer de máquina ausente, expirado, revogado ou inválido. |
| `403 Forbidden` | cabeçalho Host fora da lista permitida; mutação via cookie sem CSRF válido; mudança de senha pendente; ou a autoridade autenticada não possui a capacidade solicitada. |
| `404 Not Found` | espaço de trabalho, projeto ou página não existe; arquivo da página ausente no disco; ou um id de sessão que não é visível naquele projeto para o chamador. |
| `429 Too Many Requests` | limite de taxa de login/recuperação ou fila delimitada de KDF de senha saturada. |
| `500 Internal Server Error` | falha no pool de leitores / SQLite. O corpo é sempre um erro genérico fixo; a causa subjacente é registrada nos logs do servidor em vez de retornada, de modo que não pode vazar caminhos ou configurações para um navegador. |

## 4. Referência de endpoints

Todos os endpoints são `GET`, a menos que indicado. Caminhos sob `/api/v1/`.

### 4.1 Espaços de trabalho

```http
GET /api/v1/workspaces
```

**Resposta:** uma matriz JSON simples, `[WorkspaceSummary, …]`

```json
[
  {
    "workspace_name": "default",
    "project_count": 3,
    "page_count": 412,
    "last_updated": "2026-05-28T14:02:11.123Z"
  }
]
```

`last_updated` é `null` para um espaço de trabalho vazio.

### 4.2 Projetos

```http
GET /api/v1/projects                  # all projects across all workspaces
GET /api/v1/projects?workspace=NAME   # projects in one workspace
```

**Resposta:** uma matriz JSON simples, `[ProjectSummary, …]`

```json
[
  {
    "workspace_id": "0193e7a1-0000-7000-8000-00000000000a",
    "workspace_name": "default",
    "project_id": "0193e7a1-0000-7000-8000-00000000000b",
    "project_name": "ai-memory",
    "page_count": 138,
    "last_updated": "2026-05-28T14:02:11.123Z"
  }
]
```

`project_id` é o endereço estável de um projeto: nomes podem colidir (uma linha
gêmea legada pode carregar o nome antigo de outro projeto), e as operações administrativas
de projeto aceitam o id onde o nome for ambíguo. A linha de um projeto restrito,
id incluso, fica oculta para um chamador sem concessão de acesso.

### 4.3 Páginas (listar)

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/pages
```

**Resposta:** uma matriz JSON simples, `[PageSummary, …]`

```json
[
  {
    "path": "decisions/0007-db.md",
    "title": "Standardised on Postgres",
    "kind": "decision",
    "tier": "semantic",
    "updated_at": "2026-05-27T09:12:00.000Z"
  }
]
```

`404` se o espaço de trabalho ou projeto não existir. Uma página cujo TTL de `expires_at`
já passou é omitida, assim como a busca e `recent` a omitem; a
leitura de página única abaixo ainda a retorna.

### 4.4 Página (leitura completa)

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/pages/{*path}
```

O caminho na wiki é um curinga: `decisions/0007-db.md`, `concepts/foo/bar.md`,
etc. Retorna metadados mesclados + markdown do corpo + frontmatter + links
resolvidos + links inversos (backlinks).

**Resposta (objeto plano):**

```json
{
  "id": "01a11da7-0604-7cc1-b518-1f0e0f2d4705",
  "project": "ai-memory",
  "path": "decisions/0007-db.md",
  "title": "Standardised on Postgres",
  "kind": "decision",
  "tier": "semantic",
  "pinned": true,
  "created_at": "2026-05-27T09:12:00.000Z",
  "updated_at": "2026-05-28T11:04:33.123Z",
  "supersedes": null,
  "frontmatter": { "tags": ["adr"], "pinned": true },
  "body_markdown": "# Standardised on Postgres\n\n…",
  "links":     [ { "path": "concepts/db-rules.md", "title": "DB rules", "kind": "rule" } ],
  "backlinks": [ { "path": "sessions/2026-05-27.md", "title": "Session 2026-05-27", "kind": "session" } ]
}
```

`id` é o id da versão mais recente. Ele muda a cada nova versão, portanto é
o token a ser passado de volta como `expected_page_id` para um
`memory_write_page` ou `memory_delete_page` condicional.

`created_at` é quando a versão retida mais antiga da página foi escrita, portanto
permanece fixo entre reescritas; `updated_at` é quando a versão mais recente foi escrita.

`404` para espaço de trabalho/projeto ausente, linha de página ausente ou arquivo ausente
no disco (o corpo é lido do arquivo markdown no momento da requisição).

### 4.5 Busca

Duas formas: query-string para o caso comum de escopo único ou global, e um
corpo JSON para múltiplos escopos.

```http
GET /api/v1/search?q=karpathy&limit=20                                # global
GET /api/v1/search?q=karpathy&workspace=default&project=ai-memory     # one project
GET /api/v1/search?q=karpathy&workspace=default&project=ai-memory&kind=decision&path_prefix=decisions/
```

```http
POST /api/v1/search
Content-Type: application/json

{
  "q": "karpathy",
  "scopes": [
    { "workspace": "default", "project": "ai-memory" },
    { "workspace": "default", "project": "shared-notes" }
  ],
  "kind": "decision",
  "tier": "semantic",
  "path_prefix": "decisions/",
  "tag": "adr",
  "limit": 20
}
```

**Resposta:** um array JSON simples, `[SearchHit, …]`

```json
[
  {
    "workspace": "default",
    "project": "ai-memory",
    "path": "concepts/karpathy-wiki.md",
    "title": "Karpathy LLM Wiki pattern",
    "kind": "concept",
    "snippet": "Andrej <mark>Karpathy</mark>'s LLM wiki design …",
    "rank": -8.4
  }
]
```

Regras:

- Um `q` em branco ou omitido valida e autoriza o escopo solicitado primeiro e então retorna `200 []`.
- `limit` é limitado a `1..=100`. Padrão `10`.
- Escopo parcial é **rejeitado** com `400` (passar apenas `workspace` ou
  apenas `project` para manter o escopo inequívoco).
- `scopes` (POST) tem limite máximo de `25` entradas; não pode ser combinado com
  `workspace`/`project` no nível superior.
- Filtros opcionais de metadados de página `kind`, `tier`, `path_prefix` e `tag`
  restringem o conjunto de candidatos **antes** do ranqueamento, em ambas as
  formas. Eles exigem um projeto ou escopo explícito: uma requisição global que
  defina um deles retorna `400`. `tier` deve ser `working`, `episodic`,
  `semantic` ou `procedural` (sem distinção entre maiúsculas e minúsculas;
  qualquer outro valor retorna `400`). `kind`, `path_prefix` e `tag` têm
  espaços nas extremidades removidos, e um valor vazio significa sem filtro.
- `snippet` contém marcadores HTML do FTS5 (`<mark>…</mark>`) ao redor dos
  termos correspondidos.
- Uma busca **global** (sem escopo) é FTS5 sobre cada projeto que o chamador pode
  ler, como `memory_query(global=true)`; `rank` é a classificação FTS5.
- Uma busca **com escopo** (`workspace`+`project`, ou `scopes`) executa o ranqueador
  híbrido que `memory_query` usa para um projeto: FTS5, entidade, vetor (quando o
  servidor tem um embedder), streams de grafo e observação fundidos por RRF, o
  ajuste de autoridade delimitado (incluindo o rebaixamento padrão `trust_weight` em
  páginas `tool_result` via `[retrieval] tool_result_weight = 0.85`) e o
  reclassificador opcional (`local` `hs-rerank-1`, `llm`, `decisions-choice`, `gemini-decisions` ou `rerank-api`). A mesma consulta
  retorna a mesma ordem que `memory_query`; `rank` é a pontuação fundida negada
  e ajustada por autoridade. Vários `scopes` são mesclados pela melhor classificação por
  página.
- `rank`: **menor é melhor** em ambos os modos.

#### Busca com o rastro de recuperação

```http
GET  /api/v1/search/explain?q=karpathy&workspace=default&project=ai-memory
POST /api/v1/search/explain
```

A mesma requisição, regras de escopo, filtros e ranqueamento de `/api/v1/search`,
com o rastro que a página `/web/search?explain=1` mostra. A resposta é um objeto,
não um array puro:

```json
{
  "hits": [
    {
      "workspace": "default",
      "project": "ai-memory",
      "path": "concepts/karpathy-wiki.md",
      "title": "Karpathy LLM Wiki pattern",
      "kind": "concept",
      "snippet": "Andrej <mark>Karpathy</mark>'s LLM wiki design …",
      "rank": -0.032,
      "explain": {
        "fts_rank": 1, "fts_score": -8.4, "entity_rank": 2,
        "rrf": { "fts": 0.0164, "vector": 0.0, "graph": 0.0, "entity": 0.0161 },
        "fused": 0.0325
      }
    }
  ],
  "streams_active": ["fts", "entity", "graph", "observation"],
  "timings": { "fts_ms": 0.4, "entity_ms": 0.2, "graph_ms": 0.1, "observation_ms": 0.3 }
}
```

`explain` traz as posições e pontuações por stream do `explain=true` de
`memory_query` (`SearchExplain`) e só aparece numa busca com escopo. A busca
global é só FTS5, então informa `streams_active: ["fts"]`, um tempo `fts_ms` e
nenhum `explain` por resultado. Um `q` vazio retorna
`{"hits": [], "streams_active": [], "timings": null}` depois das verificações
de escopo. A resposta de `/api/v1/search` sem o rastro não muda.

### 4.5.1 Nomes

```http
GET /api/v1/names?q=<texto>&limit=<n>
```

Encontra projetos e páginas pelo nome enquanto a pessoa digita, para uma lista
como a do "@" do assistente. O texto da página nunca entra na busca.

```json
{
  "projects": [{ "workspace": "e2e-ws", "project": "estoque" }],
  "pages": [
    {
      "workspace": "e2e-ws",
      "project": "e2e-proj",
      "path": "notes/x.md",
      "title": "Página semeada do E2E"
    }
  ]
}
```

- `q` é dividido em palavras em tudo que não é letra nem número, então aspas,
  `OR` ou `*` não têm significado especial. Maiúsculas e acentos não contam:
  `historico` encontra `histórico`. Um `q` sem letra nem número recebe `400`, e o
  que passa de 4096 bytes é descartado, como na busca.
- Toda palavra precisa ser o começo de uma palavra do título, do caminho, do
  projeto ou do workspace da página, e cada uma pode casar com um deles:
  `estoque cont` encontra a página `Contagem mensal` do projeto `estoque`. Um
  projeto casa pelo próprio nome e pelo do workspace.
- As palavras também podem vir coladas: `ligaproje` encontra `Ligação entre
  projetos`. Cada pedaço é o começo de uma palavra do mesmo nome, na ordem, e tem
  pelo menos três letras, a não ser que seja a palavra inteira ou o último pedaço.
- As páginas vêm nesta ordem: o título começa com o texto; o título tem todas as
  palavras; o título e o caminho têm todas; as que dependem do nome do projeto ou
  do workspace; as encontradas só por palavras coladas. Em cada grupo, as páginas de sessão vêm por último e
  as atualizadas mais recentemente, primeiro.
- Os projetos cujo nome começa com o texto vêm primeiro, depois os outros e, por
  fim, os encontrados só por palavras coladas; em cada grupo, primeiro os de atividade mais recente.
- `limit` vale para cada lista e é limitado a `1..=50`. Padrão `8`. Um valor que
  não é um número inteiro recebe `400`.
- Quem chama vê os projetos e as páginas que uma busca global cobre (§4.5), e
  quem chega por um proxy confiável, que não pode fazer busca global, recebe o
  mesmo `403`. A resposta é `Cache-Control: private, no-store`.
- O servidor faz uma dessas buscas por vez; as outras esperam a vez. Espere uma
  pausa na digitação e cancele o pedido que o próximo substitui.
- Em texto escrito sem espaços entre as palavras, como o japonês, uma sequência
  inteira é uma palavra: ela é encontrada pelo começo, não pelo meio. Em árabe,
  uma palavra com artigo é encontrada digitando também o artigo, e os sinais de
  vogal contam.

### 4.6 Recentes

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/recent?limit=20
```

Páginas com `is_latest = 1` cujo TTL `expires_at` ainda não passou, ordenadas por
`updated_at` DESC por instante, com caminho ascendente para registros de data e hora iguais.
A precisão de fração de segundo nos registros de data e hora serializados não altera essa
ordem. `limit` limitado a `1..=100`, padrão `10`.

Toda superfície de leitura usa o mesmo contrato de `kind`. Um `kind` explícito no
frontmatter tem precedência; caso contrário, as famílias de caminho `_rules/`, `_slots/`, `sessions/`,
`decisions/`, `gotchas/`, `concepts/`, `procedures/` e `notes/` derivam
`rule`, `slot`, `session`, `decision`, `gotcha`, `concept`, `procedure` e
`note`, respectivamente. Outros caminhos recorrem a `fact`.

**Resposta legada:** um array JSON simples de objetos `PageSummary`.

```json
[
  {
    "path": "sessions/2026-05-28.md",
    "title": "Session 2026-05-28",
    "kind": "session",
    "updated_at": "2026-05-28T14:02:11.123Z"
  }
]
```

Forneça `updated_since` (RFC 3339) ou `cursor` para optar pela paginação incremental:

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/recent?updated_since=2026-09-30T00%3A00%3A00Z&limit=20
```

```json
{"pages": [], "next_cursor": null}
```

O corte é exclusivo (`updated_at > updated_since`). Os resultados são ordenados
por `(updated_at, path)` ascendente e buscados com uma consulta SQL delimitada. Passe
`next_cursor` inalterado para continuar; um corte opcional deve corresponder ao corte do
cursor. Os cursores usam base64 seguro para URL com versão e sem preenchimento, são opacos para os
clientes e são limitados a 8192 caracteres (6144 bytes decodificados). Eles estão vinculados
ao espaço de trabalho e projeto. Cursores inválidos, de escopo externo ou conflitantes
retornam 400. Cada requisição verifica novamente a autorização e usa
`Cache-Control: private, no-store`.

Resultados incrementais omitem páginas substituídas e expiradas, incluindo páginas fixadas expiradas.
Eles não fornecem snapshot ou feed de exclusão: alterações simultâneas podem aparecer
em uma página posterior, e páginas excluídas ou expiradas ficam ausentes. Chamadas sem nenhum
dos parâmetros retêm o array legado, a ordem decrescente e o comportamento de cache.

### 4.7 Briefing (snapshot estruturado)

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/briefing?limit=10
```

Mesmo payload que `memory_briefing` retorna: contagens + janelas de atividade +
última observação + handoffs abertos + `_rules/` + `_slots/` + N páginas mais
recentes, mais `lint` (as contagens de `_lint/report.md`) quando o projeto tem um
relatório. Sem LLM, determinístico.

**Resposta:** `BriefingSnapshot`

```json
{
  "counts": {
    "pages_latest": 138,
    "pages_all": 162,
    "sessions": 27,
    "observations": 4198
  },
  "activity_7d":  { "days": 7,  "sessions": 6,  "observations": 921,  "pages_updated": 41 },
  "activity_30d": { "days": 30, "sessions": 24, "observations": 3712, "pages_updated": 102 },
  "last_observation_at": "2026-05-28T13:58:02.123Z",
  "pending_handoff_count": 0,
  "rules": [{ "path": "_rules/postgres.md", "title": "Postgres only", "kind": "rule",  "updated_at": "…" }],
  "slots": [{ "path": "_slots/focus.md",    "title": "Current focus", "kind": "slot",  "updated_at": "…" }],
  "recent_pages": [
    { "path": "sessions/2026-05-28.md", "title": "Session 2026-05-28", "kind": "session", "updated_at": "…" }
  ]
}
```

### 4.8 Visão geral (agregados de workspace + projeto)

```http
GET /api/v1/workspaces/{workspace}/overview?limit=10
GET /api/v1/workspaces/{workspace}/projects/{project}/overview?limit=10
GET /api/v1/workspaces/{workspace}/projects/{project}/handoffs?state=open&limit=50
GET /api/v1/workspaces/{workspace}/projects/{project}/handoffs?all_owners=true
```

### Listagem de handoffs

`state` aceita `open` | `accepted` | `expired`; omita-o para listar todos os estados,
que é como você encontra um bastão que já foi consumido. Os resultados são delimitados por
proprietário: um chamador autenticado vê os seus próprios mais os handoffs compartilhados, um
navegador anônimo vê apenas os compartilhados. Um handoff com proprietário (e o texto derivado
de prompt dentro dele) nunca é renderizado para alguém a quem ele não pertence.
O mesmo escopo se aplica ao campo `handoff` de ambos os endpoints de visão geral e
ao `pending_handoff_count`, de modo que a contagem e a busca sempre concordem.
Para recuperação, uma requisição autorizada como root pode passar `all_owners=true` para listar as
linhas de todos os operadores. Requisições de usuário e anônimas recebem `403`; o padrão permanece
próprio mais compartilhado, inclusive para o root.

Em um servidor que autentica, os campos da listagem derivados de prompt
(`summary`, `open_questions`, `next_steps`) são servidos a um chamador que o servidor
possa identificar e ao operador root; um handoff automático os sintetiza
literalmente a partir dos prompts do operador, e a listagem retorna todo o
histórico do projeto em vez da única linha aberta mais recente. Um chamador que não seja
identificado nem root tem os campos ausentes e `redacted` definido como `true`; os metadados
(estado, registros de data e hora, agente, cwd, arquivos tocados, propriedade) são sempre servidos. Um
servidor sem autenticação configurada serve os corpos, já que ele já serve todo
corpo de página sem autenticação.

"Possa identificar" significa a identidade que o próprio nível de autenticação resolveu
(`ActorContext::identity_key()`): o par emissor/sujeito afirmado quando houver
um, caso contrário o nome de usuário. Um ingress que termina OIDC e encaminha ambos
`X-Memory-Actor-Issuer` e `X-Memory-Actor-Sub`, portanto, lê seus próprios
handoffs e os compartilhados com `redacted: false`, e nenhum degrau da cadeia de
autenticação produz um
chamador autenticado mas inominável hoje. O braço de redação é um piso
à prova de falhas, não um nível ativo. `owner` / `accepted_by` contêm a chave de armazenamento qualificada
(`user:alice`, `oidc:<issuer-byte-length>:<issuer><subject>`).

```json
{
  "handoffs": [
    {
      "id": "01930…",
      "agent": "claude-code",
      "from_session_id": "5f0c…",
      "at": "2026-07-28T12:00:00Z",
      "state": "accepted",
      "summary": "…",
      "open_questions": [],
      "next_steps": [],
      "redacted": false,
      "files_touched": [],
      "owner": "user:alice",
      "accepted_by": "user:alice",
      "accepted_by_agent": "codex",
      "accepted_by_session": "9a71…",
      "accepted_at": "2026-07-28T13:00:00Z"
    }
  ]
}
```

Cada linha também traz os ids de sessão (#2733): `from_session_id` é a sessão
que escreveu o handoff e `accepted_by_session` a sessão que o reivindicou, cada
um o UUID canônico e `null` quando nenhum foi registrado (nunca preenchido a
partir do agente, operador, cwd ou horário). `accepted_by_agent` é o harness que
o reivindicou; `accepted_by` continua sendo o operador.

Reúne o que um frontend geralmente precisa em sua visualização inicial em uma única viagem de ida e volta.

**Visão geral do espaço de trabalho** retorna o handoff aberto mais recente em todo o espaço de trabalho,
mais `briefing` e `health` agregados em todos os seus projetos:

```json
{
  "handoff":  { "agent": "claude-code", "at": "…", "project": "ai-memory", "summary": "…", "open_questions": [ … ], "next_steps": [ … ] },
  "briefing": { "counts": { … }, "activity_7d": { … }, "rules": [ … ], "recent_pages": [ … ] },
  "health":   { "stale": 4, "duplicates": 1, "contradictions": 0, "orphans": 12,
                "audited_at": null, "stale_pages": [HealthPage, …],
                "duplicate_pages": [ … ], "orphan_pages": [ … ] }
}
```

**Visão geral do projeto** usa o mesmo formato de resposta, delimitado àquele projeto. Em
qualquer uma das respostas, `handoff` é `null` quando nenhum handoff aberto corresponde ao escopo:

```json
{
  "handoff":  { "agent": "claude-code", "at": "…", "project": "ai-memory", "summary": "…", "open_questions": [ … ], "next_steps": [ … ] },
  "briefing": { … },
  "health":   { … }
}
```

`HealthPage`:

```json
{
  "workspace": "default",
  "project": "ai-memory",
  "path": "concepts/old-thing.md",
  "title": "Old thing",
  "kind": "concept"
}
```

> Nota: `handoff` **não** é consumido pela API de leitura. O
> handoff permanece "aberto" e ainda pode ser aceito pelo próximo agente.

### 4.9 Grafo entre projetos

```http
GET /api/v1/graph
GET /api/v1/graph?workspace={workspace}&project={project}
```

Retorna todo wikilink resolvido cujos endpoints estejam em projetos
diferentes, com espaço de trabalho + projeto + caminho de ambos os endpoints. Útil para
renderizar uma visualização de dependências em nível de projeto na SPA. Omita a query
string para o grafo inteiro. `workspace` e `project` devem ser fornecidos
juntos e mantêm apenas as arestas que tocam aquele projeto; passar apenas um
deles é `400`. Um projeto desconhecido ou ilegível é a mesma recusa
que as outras rotas com escopo (`404` / `403`). Com a autorização ativada, uma
aresta ainda exige que ambas as extremidades sejam legíveis.

```json
{
  "edges": [
    {
      "from_workspace": "default",
      "from_project":   "ai-memory",
      "from_path":      "decisions/0014-storage.md",
      "to_workspace":   "default",
      "to_project":     "infra",
      "to_path":        "runbooks/sqlite-wal.md"
    }
  ]
}
```

### 4.9.1 Grafo de links do projeto

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/graph
```

Páginas mais recentes não expiradas naquele projeto e os wikilinks do
mesmo projeto resolvidos entre elas. Links entre projetos e não resolvidos são omitidos.
Quando o projeto tem mais de 120 páginas ativas, a resposta mantém as
páginas com o maior número de vizinhos no mesmo projeto e, em seguida, as atualizadas mais
recentemente, e define `truncated` como `true`. A mesma regra de leitura por
projeto que a lista de páginas se aplica.

```json
{
  "workspace": "default",
  "project": "ai-memory",
  "truncated": false,
  "nodes": [
    { "path": "decisions/0014-storage.md", "title": "Storage", "degree": 2 }
  ],
  "edges": [
    { "from_path": "concepts/wiki.md", "to_path": "decisions/0014-storage.md" }
  ]
}
```

### 4.9.2 Páginas vinculadas a arquivos do código-fonte

```http
GET /api/v1/source-files?workspace={workspace}&project={project}
```

Páginas mais recentes não expiradas em `{workspace}/{project}` cujo frontmatter declara ao
menos uma entrada válida em `source_files` (`{ path, commit }`), ordenadas por `path`
ascendente. Usado por `ai-memory check-diff` para cruzar arquivos alterados no git contra
páginas vinculadas em `_rules/`, `decisions/`, `gotchas/` e demais páginas duráveis.

Tanto `workspace` quanto `project` são obrigatórios (com espaços nas extremidades removidos;
omitir qualquer um retorna `400`). Impõe a consulta protegida sem criação
`ProjectAccess::Read` e `readable_repository_filter` (`404` / `403` para projeto inexistente
ou restrito sem concessão) e define `Cache-Control: private, no-store`.

**Resposta:** um array JSON simples, `[PageWithSourceFiles, …]`

```json
[
  {
    "path": "decisions/0014-storage.md",
    "title": "Storage",
    "tier": "semantic",
    "kind": "decision",
    "source_files": [
      { "path": "crates/ai-memory-store/src/writer.rs", "commit": "d0b3749" }
    ]
  }
]
```

`kind` traz o `kind` explícito do frontmatter da página, ou `null` quando omitido.

### 4.10 Ícone da aba do navegador

```http
GET /favicon.ico
```

Retorna o mesmo PNG transparente que a interface web integrada serve como
logotipo do cabeçalho. Os navegadores buscam esse caminho automaticamente. A rota está
presente sempre que a interface web estiver ativada (`--enable-web`) e é
montada na raiz absoluta do host, fora de `--base-path` e fora
do aninhamento `/web`, para que a busca automática do navegador o alcance mesmo
sob uma implantação em subcaminho. A resposta é `image/png` apesar da
URL `.ico` (navegadores modernos aceitam ícones PNG), e a rota é
**isenta de autenticação e de allowlist de host**: uma nova aba pode buscar o
ícone antes do login, e o PNG incorporado é o mesmo que qualquer visitante de `/web`
já vê, portanto a superfície de vazamento de informações é nula.

### 4.11 Sessões

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions?limit=20&offset=0&include_open=false
```

Sessões que tocaram o projeto, as mais novas primeiro: uma sessão é listada quando sua
linha está ancorada no projeto OU pelo menos uma de suas observações foi registrada
lá, de modo que uma sessão que mudou de repositório no meio do caminho aparece em ambos.
`observation_count` conta apenas as linhas deste projeto. `limit` limitado a
`1..=100`, padrão `20`; `offset` padrão `0`; `include_open` padrão
`false` (apenas sessões efetivamente encerradas). Observações substantivas no
projeto solicitado após o encerramento persistido fazem a visualização de leitura abrir a sessão
novamente: `ended_at` é `null`, e `include_open=false` a exclui.
Observações apenas de ciclo de vida não a reabrem. O encerramento armazenado continua sendo a marca
d'água de finalização do gravador, e esta leitura não altera o histórico nem a admissão
de handoffs. Filtrado por proprietário como handoffs: um
chamador que o servidor possa identificar vê suas próprias sessões mais as não atribuídas;
um chamador anônimo vê apenas as não atribuídas. Nunca armazenado em cache (`no-store`).

**Resposta:** `{ "sessions": [SessionSummary, ...] }`

```json
{
  "sessions": [
    {
      "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
      "cwd": "/home/me/src/app",
      "agent_kind": "claude-code",
      "started_at": "2026-08-16T09:12:03.412Z",
      "ended_at": "2026-08-16T10:47:55.001Z",
      "observation_count": 143,
      "actor_user": null,
      "consolidation": {"state": "completed", "attempts": 1}
    }
  ]
}
```

`consolidation` é `null` quando não existe nenhum job para aquela sessão no projeto
solicitado. Caso contrário, contém o estado da geração mais recente (`pending`,
`running`, `completed`, `failed` ou `superseded`) e a contagem de tentativas. Os jobs são
selecionados no mesmo escopo e consulta que as sessões filtradas por proprietário; erros do
provedor são omitidos. Isso relata o estado do job, não o frescor de cada página.

### 4.12 Observações da sessão

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions/{session_id}/observations?limit=50&offset=0&order=asc&kinds=user-prompt,stop&q=migration&body_max_chars=4000
```

Observações brutas de hook de uma sessão (prompts, chamadas de ferramenta, stops) como armazenadas,
paginadas. Apenas as linhas que caíram em `{workspace}/{project}` são retornadas;
`elided_other_scope` conta as linhas que a mesma sessão deixou em outro projeto.
A sessão deve estar visível sob o mesmo predicado de 4.11 (linha ou
observação no projeto, filtro de proprietário passa), caso contrário `404`. `limit`
limitado a `1..=200`, padrão `50`; `offset` padrão `0`; `order` é `asc`
(ordem de captura, padrão) ou `desc`; `kinds` é uma lista separada por vírgulas de
`session-start`, `user-prompt`, `pre-tool-use`, `post-tool-use`,
`pre-compact`, `post-compaction`, `notification`, `stop`, `session-end`,
`other`; `q` é uma consulta FTS5 restrita à sessão; `body_max_chars`
limitado a `200..=16384`, padrão `4000`, e um corpo mais longo termina com um marcador
visível `[body truncated; N chars omitted]`. `total` conta as linhas dentro do escopo
correspondentes a `kinds` e `q`, portanto pagine em `offset` sem uma segunda
chamada. Os corpos foram higienizados e delimitados na ingestão; trate-os como texto
histórico não confiável. Nunca armazenado em cache (`no-store`). Mesmo payload que a ferramenta MCP
`memory_read_session_observations`.

**Resposta:** `{ "session": SessionSummary, "observations": [ObservationRecord, ...], "total", "offset", "limit", "order", "elided_other_scope", "body_max_chars" }`

```json
{
  "session": {
    "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
    "cwd": "/home/me/src/app",
    "agent_kind": "claude-code",
    "started_at": "2026-08-16T09:12:03.412Z",
    "ended_at": "2026-08-16T10:47:55.001Z",
    "observation_count": 143,
    "actor_user": null,
    "consolidation": null
  },
  "observations": [
    {
      "id": "0198f0a2-4d5e-7f60-9a0b-1c2d3e4f5a6b",
      "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
      "kind": "user-prompt",
      "title": "User prompt",
      "body": "Add a migration for the sessions table ...",
      "importance": 5,
      "created_at": "2026-08-16T09:12:10.020Z",
      "extension": null,
      "source_event": null
    }
  ],
  "total": 12,
  "offset": 0,
  "limit": 50,
  "order": "asc",
  "elided_other_scope": 0,
  "body_max_chars": 4000
}
```

### 4.13 Histórico e diff de páginas

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/history/{*path}?limit=50&offset=0&from={id}&to={id}
```

Cada versão armazenada de um caminho de página, as mais novas primeiro, e um diff unificado
entre duas delas. Versões substituídas (`is_latest: false`) são listadas: uma
versão que outra gravação substituiu permanece legível, portanto dois gravadores simultâneos
aparecem. `limit` limitado a `1..=200`, padrão `50`; `offset` padrão `0`;
`total` conta cada versão no caminho. `to` tem como padrão a versão mais
recente, `from` a versão que `to` substituiu (nenhuma para uma primeira versão, que
então faz diff contra vazio). Ambos são ids de versão desta listagem (o `id`
também retornado por §4.4). Um id de outro projeto, espaço de trabalho ou caminho é um
`404`, o mesmo que um desconhecido; um id malformado é um `400`. Um caminho sem
versões é um `404`. Versões expiradas seguem a regra de TTL de qualquer outra leitura:
uma versão cujo `expires_at` já passou não é listada e seu id é um `404`,
e uma página cuja versão ativa expirou não tem histórico algum (`404`), porque
a próxima varredura de esquecimento exclui todas as linhas em seu caminho. Um link `supersedes` para uma
versão oculta é `null`. Nunca armazenado em cache (`no-store`).

O diff é delimitado. Um lado maior que 512 KiB ou 10.000 linhas, ou um par com
mais de 1.000 linhas alteradas de distância, retorna `status: "too_large"` com um
`reason` e sem hunks. Caso contrário, `hunks` carrega no máximo 2.000 linhas, com
três linhas de contexto, e `truncated: true` quando o teto o interrompeu.
Os corpos são textos de página não confiáveis; renderize-os escapados.

**Resposta:**

```json
{
  "workspace": "default",
  "project": "app",
  "path": "notes/plan.md",
  "total": 2,
  "offset": 0,
  "limit": 50,
  "versions": [
    {
      "id": "01a1…b2",
      "supersedes": "01a1…a7",
      "is_latest": true,
      "title": "Plan",
      "tier": "semantic",
      "created_at": "2026-10-12T09:12:00.000Z",
      "body_chars": 412,
      "author": { "username": "carol" }
    },
    {
      "id": "01a1…a7",
      "supersedes": null,
      "is_latest": false,
      "title": "Plan",
      "tier": "semantic",
      "created_at": "2026-10-11T17:40:12.000Z",
      "body_chars": 380
    }
  ],
  "diff": {
    "from": { "id": "01a1…a7", "title": "Plan", "created_at": "2026-10-11T17:40:12.000Z" },
    "to":   { "id": "01a1…b2", "title": "Plan", "created_at": "2026-10-12T09:12:00.000Z" },
    "status": "changed",
    "truncated": false,
    "hunks": [
      {
        "old_start": 3, "old_len": 2, "new_start": 3, "new_len": 2,
        "lines": [
          { "op": " ", "text": "shared line" },
          { "op": "-", "text": "revision 0" },
          { "op": "+", "text": "revision 1" }
        ]
      }
    ]
  }
}
```

`author` é omitido para uma gravação não atribuída. `status` é `same`, `changed`
ou `too_large`; `from` é `null` quando `to` não substituiu nada neste caminho.

### 4.14 Uso de tokens

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/usage?calls_sort=recent&calls_offset=50
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions/{session_id}/usage
```

A aba Tokens da página do projeto e o painel de uso da página da sessão, em
JSON: totais de cobertura e uma página de até 50 respostas medidas. Os filtros
são os do painel: `calls_q` (substring literal do id da resposta, do modelo ou
do harness, até 256 caracteres), `calls_sort` (`tokens`, o padrão, ou
`recent`), `calls_signal` (`all` ou `signals`), `calls_offset`, `calls_model`,
`calls_agent` (um nome de `AgentKind`), `calls_session` (um id de sessão),
`calls_from` / `calls_until` (RFC 3339 ou `YYYY-MM-DD[THH:MM[:SS]]`, UTC, com
`from` antes de `until`), `calls_turn` e `calls_tool`. Um valor inválido
retorna `400`.

As sessões passam pelo filtro de dono como na §4.11: um usuário vê as respostas
das próprias sessões e das compartilhadas, o root vê as de todos os operadores.
A rota da sessão aplica antes o mesmo predicado de visibilidade da §4.12, então
uma sessão que não deixou nada no projeto, ou que pertence a outro operador,
retorna `404`. Nunca vai para cache (`no-store`).

```json
{
  "workspace": "default",
  "project": "app",
  "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
  "call_count": 12,
  "input": 48210, "output": 9120, "cache_read": 310000, "cache_write": 21000,
  "matching_calls": 12,
  "matching_tokens": 388330,
  "offset": 0,
  "page_size": 50,
  "calls": [
    {
      "call_id": "resp_01",
      "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
      "agent": "codex",
      "model": "gpt-5",
      "input": 1200, "output": 900, "cache_read": 104000, "cache_write": 0,
      "total": 106100,
      "observed_at": "2026-12-18T10:02:11.000Z",
      "response_at": null,
      "turn_id": "turn-7",
      "response_id": null,
      "signal": "large_context",
      "tools": [{ "id": "call_9", "name": "shell", "relation": "requested", "is_error": null }]
    }
  ]
}
```

O `session_id` no nível de cima só aparece na rota da sessão. `signal` é a
coluna Sinal do painel: `above_3x_average` (mais que o triplo da resposta
média, quando há cinco ou mais medidas), `large_context` (100.000 tokens de
contexto ou mais), `long_output` (20.000 tokens de saída ou mais) ou `null`. As
ferramentas trazem só nomes e ids, nunca a entrada ou a saída delas.

### 4.15 Recuperações da sessão

```http
GET /api/v1/workspaces/{workspace}/projects/{project}/sessions/{session_id}/retrievals?offset=0&limit=25
```

O histórico opcional de recuperações da sessão (`[retrieval] record_history`), do mais
novo para o mais antigo, como `/web/w/{workspace}/{project}/s/{id}/retrievals`
mostra. A visibilidade da sessão segue a §4.12 (`404` para uma sessão de outro
operador ou que nunca passou por este projeto). `limit` limitado a `1..=200`,
padrão `25`; um offset além do fim devolve `records` vazio com o `total` real.
O texto da consulta foi saneado na captura e continua não confiável. Nunca vai
para cache (`no-store`).

```json
{
  "session_id": "0198f0a2-3c4d-7e5f-8a9b-0c1d2e3f4a5b",
  "total": 1,
  "offset": 0,
  "limit": 25,
  "records": [
    {
      "id": "0198f0b1-…",
      "created_at": "2026-12-18T10:05:00Z",
      "query": "token rotation",
      "scope_kind": "project",
      "source": "fts,entity",
      "result_limit": 10,
      "min_relevance": null,
      "filters": null,
      "duration_us": 4200,
      "result_count": 1,
      "notice": null,
      "hits": [
        { "position": 0, "page_path": "notes/rotation.md", "page_version": null, "relevance": 0.73, "explanation": null }
      ]
    }
  ]
}
```

### 4.16 Workstreams gerenciados (só root)

```http
GET /api/v1/workstreams?page=1
```

A visão de `/web/workstreams`: workstreams gerenciados de todos os escopos, 100
por página, trabalho ativo e interrompido primeiro. Como cruza escopos, só o
root tem acesso quando o servidor distingue operadores (`401` para anônimo,
`403` para qualquer outro chamador); uma instalação de operador único é
admitida. As linhas trazem só o estado do ciclo de vida, nunca caminhos de
checkout, fingerprints, donos de lease, ids de sessão nativa ou texto de
transcrição. Nunca vai para cache (`no-store`).

```json
{
  "page": 1,
  "has_next": false,
  "workstreams": [
    {
      "workstream_id": "0198…",
      "workspace": "default",
      "project": "app",
      "name": "billing refactor",
      "status": "active",
      "latest_run_id": "0198…",
      "latest_agent": "codex",
      "event_count": 42,
      "linked_harnesses": ["codex", "claude-code"],
      "last_active_at": "2026-12-18T10:00:00Z",
      "latest_started_at": "2026-12-18T09:00:00Z",
      "latest_ended_at": null
    }
  ]
}
```

`status` é `active`, `interrupted`, `completed` ou `empty`.

### 4.17 Contagem de mensagens pendentes

```http
GET /api/v1/inbox/pending-counts
```

Mensagens de agente pendentes por projeto que o chamador pode ler, com mais
pendências primeiro. O selo da navegação (`/web/inbox/notifications`) lista os
cinco primeiros; esta rota lista todos. Só contagens e nomes, nunca assunto ou
corpo. Nunca vai para cache (`no-store`).

```json
{
  "pending": 3,
  "project_count": 2,
  "projects": [
    { "workspace": "default", "project": "app", "pending": 2 },
    { "workspace": "default", "project": "docs", "pending": 1 }
  ]
}
```

### 4.18 Transcrição do assistente

```
POST /api/v1/assistant/transcribe
Content-Type: audio/webm
```

O corpo é a própria gravação: WebM, Ogg, MP4/M4A ou WAV. A resposta é
`{ "text": "..." }`. Uma sessão por cookie precisa do cabeçalho CSRF, como todo
`POST`. Só funciona quando o operador configurou um serviço de fala
([configuração](llm-providers.md#fala-para-texto-no-assistente-web)).

`GET /api/v1/assistant/status` diz se a gravação deve ser oferecida, em um campo
ao lado de `available` e `reason`, que descrevem o modelo de chat:

```json
{
  "available": true,
  "reason": "ok",
  "transcription": { "available": true, "max_bytes": 8388608, "max_seconds": 120 },
  "mentions": true
}
```

Os dois limites são `0` enquanto `transcription.available` for `false`. O cliente
encerra a gravação em `max_seconds`; o servidor aplica somente `max_bytes`.

Os erros trazem um `code` estável ao lado de `error`:

| Status | `code` | Quando |
|---|---|---|
| `400` | `empty_audio` | o corpo está vazio |
| `400` | `invalid_audio` | os bytes não abrem nenhum dos contêineres aceitos |
| `400` | `unreadable_body` | o envio foi interrompido antes do fim |
| `413` | `too_large` | a gravação passa de `max_bytes` |
| `415` | `unsupported_audio` | `Content-Type` está ausente ou não nomeia um tipo de áudio aceito |
| `502` | `service_failed` | o serviço de fala falhou, ou a resposta dele não tinha texto |
| `503` | `not_configured` | nenhum serviço de fala está configurado |
| `503` | `busy` | o serviço continuou ocupado depois de uma nova tentativa, o servidor já tem duas gravações em andamento, ou esta pessoa já tem uma |
| `504` | `timeout` | envio e transcrição juntos passaram de 60 segundos, ou o envio parou por 10 |

`401` e `403` vêm das verificações compartilhadas de login e CSRF e não têm
`code`. A mensagem do próprio serviço de fala nunca é devolvida nem registrada em
log. Fechar a conexão cancela a chamada.

### 4.19 Menções no assistente

```
POST /api/v1/assistant/turn
```

Uma pergunta pode dizer de quais projetos e páginas trata, em geral escolhidos com
"@". Cada item de `messages` com `role: "user"` aceita uma lista opcional
`mentions`:

```json
{
  "messages": [
    {
      "role": "user",
      "text": "compare @appliance com @Contrato da API",
      "mentions": [
        { "workspace": "default", "project": "appliance" },
        { "workspace": "default", "project": "skedly", "path": "notes/api-contract.md" }
      ]
    }
  ],
  "scope": { "workspace": "default", "project": "skedly" }
}
```

Sem `path` o item é um projeto; com `path`, uma página. Uma mensagem aceita no
máximo 10 menções; acima disso a resposta é `400`. Ofereça o "@" somente quando
`GET /api/v1/assistant/status` trouxer `"mentions": true`; um servidor sem o campo
ignora a lista.

- **Páginas** são lidas antes do primeiro passo do modelo. Cada uma é um evento
  `step` de `read_page` e pode aparecer em `citations`. Muitas páginas longas
  dividem 60.000 caracteres, e o modelo é avisado de que a página cortada foi lida
  em parte.
- **Projetos** limitam `search` e `recent`: sem um projeto próprio, essas
  ferramentas cobrem os projetos mencionados e nenhum outro, mesmo quando nada é
  encontrado. O modelo ainda pode indicar outro projeto ou pedir todos.
- **`scope`** continua a ser "aqui" e "este projeto". É também o destino de uma
  proposta que não nomeia projeto. Em um turno com `scope`, uma proposta de página
  também pode ter como alvo um projeto mencionado na última pergunta em que a
  pessoa tenha escrita. Mencionar uma página permite propor mudança somente nela:
  em nenhuma outra página do projeto dela, e sem criá-la quando não existe.
  `merge_project`, `rename_project` e `move_project` aceitam um projeto mencionado na
  última pergunta, de qualquer tela; as outras operações de administrador ficam no
  projeto do `scope`.
- **Perguntas anteriores** mantêm suas menções no histórico enviado ao modelo.
  Envie-as em todo turno. Só as da última pergunta guiam o turno.

Uma menção passa pela mesma verificação de leitura de qualquer chamada de
ferramenta. A que não existe e a que a pessoa não pode ler recebem a mesma
resposta, e o turno segue sem ela.

#### Onde uma pergunta é procurada

Sem menções, `search` cobre o projeto do `scope`, ou tudo o que a pessoa pode ler
quando não há um. A partir de um `scope`, a busca vai além em dois casos e mostra à
parte o que acha fora dele:

- A última pergunta, ou a anterior, nomeia outro projeto que a pessoa pode ler.
  Maiúsculas, acentos e pequenos erros de digitação no nome não importam, e o nome
  exato pode ter qualquer número de palavras. Um nome que é uma só palavra corrente,
  como `web` ou `notes`, só conta quando está escrito como nome: entre aspas, depois de
  "@", depois do workspace e de uma `/`, ou ao lado da palavra "projeto". Um pedaço de
  endereço, caminho, nome de arquivo ou e-mail não é nome: `notebook.example.dev` não
  nomeia `notebook` nem `example.dev`. Estes nomeiam seus projetos:
  `https://example.dev`, `default/notebook`, `notebook/garden` quando os dois são
  projetos, e a URL de um repositório, como `https://example.com/acme/api` para
  `acme-api`, também com `.git`, `#…` ou `?…` no fim. Uma issue dele, `acme/api#7`,
  também. Todo projeto legível com esse nome é buscado, até quatro no total, e o
  resultado diz quais ficaram de fora. O projeto aberto fica com pelo menos cinco dos
  dez resultados, e os da última pergunta dividem o resto; o que um lado não usa vai
  para o outro. Um projeto que só a pergunta anterior nomeia fica com o que sobrar. A
  busca que passa `project` dá os dez resultados a esse projeto, inclusive ao aberto,
  salvo no caso descrito abaixo. Os projetos nomeados e ainda não buscados no turno vêm
  então à parte, com até três resultados a mais no total. Quando o resultado deixa de
  fora páginas que achou em um projeto, ele diz qual chamada as mostra.
- Nenhuma página achada tem ao menos metade das palavras que importam na pergunta ou
  em um dos textos da busca. Os outros projetos que a pessoa pode ler também são
  buscados. Uma sigla conta como palavra que importa, também a de duas letras. Quando
  ela se escreve como uma palavra comum, caso de "IT", as maiúsculas a distinguem.

O modelo pode tirar o nome de um projeto de dentro de um endereço. Quando a busca passa
um projeto cujo nome só aparece nas perguntas dentro de um endereço, caminho, nome de
arquivo ou e-mail, os outros projetos que a pessoa pode ler também são buscados. O
projeto passado fica com pelo menos cinco dos dez resultados, e o que um lado não usa
vai para o outro. A mesma chamada repetida cobre só aquele projeto, com os dez. O
projeto é buscado sozinho desde o início quando é o aberto, quando a pessoa o mencionou,
quando um resultado do turno o mostrou ou quando a chamada traz o id dele.

Sem projeto aberto, a busca que passa um projeto pelo nome mantém todos os resultados
dele, até dez e na mesma ordem, também quando o projeto tem uma resposta. As páginas dos
outros projetos que a pessoa pode ler vêm à parte: ficam com os lugares que aquele
projeto não ocupa, e com pelo menos cinco. Uma menção, um id, um projeto já buscado no
turno e o proxy confiável mantêm essa busca só no projeto.

Quando uma busca só em um projeto responde, o servidor também busca nesse projeto
pelas palavras da pergunta, uma vez por projeto em cada turno, e mostra à parte, sob
linha própria, até cinco páginas que ela não mostrou. Os resultados da busca mantêm a
ordem, o passo conta só eles e quem chega por proxy confiável não recebe essa parte. Uma busca em todos os
projetos faz o mesmo: as palavras da pergunta são procuradas em todos os
projetos que a pessoa pode ler, uma vez por turno, e até cinco páginas que a
primeira busca não mostrou vêm à parte, sob a mesma linha.

A busca em todos os projetos procura cada texto como foi escrito, e esses resultados
vêm primeiro. Quando um texto tem palavras comuns, como "como" ou "que", o servidor
também busca sem elas e acrescenta até cinco páginas que a primeira busca não mostrou.

Um projeto que a pessoa não pode ler nunca é nomeado, e nomeá-lo dá o mesmo resultado
que nomear um que não existe. Quem chega por proxy confiável fica no projeto da
chamada.

A busca em um só projeto que acha de uma a quatro páginas também dá ao modelo até dez
títulos de outras páginas dele, sem o texto. Quando as buscas de um turno não mostraram
nenhuma página, o servidor busca mais uma vez com as palavras da pessoa: as que
importam, todas as da pergunta, sem a pontuação, e as da pergunta anterior. Nenhuma delas
vale como sintaxe de busca e, no texto com todas as palavras, um nome como `my-app` ou um
endereço é procurado inteiro e pelas partes. Essa busca é um evento
`step` e não gasta passo do modelo. O servidor busca por conta própria no máximo uma vez por turno.

Antes da resposta, o servidor pode ler até três páginas que a busca mostrou com
palavras da pergunta e que o modelo não nomeou, cada uma como um evento `step` de
`read_page`. Nenhuma dessas leituras começa depois que o turno juntou mais de 20.000
caracteres.

### 4.20 Imagens no assistente

```
POST /api/v1/assistant/turn
```

Uma pergunta pode levar imagens. Só funciona quando o operador liga
[`assistant_images`](../config-properties.md) e o provedor que responde aceita
imagens ([quais aceitam](llm-providers.md#imagens-em-uma-mensagem-do-usuário)).
Ofereça o recurso somente quando `GET /api/v1/assistant/status` trouxer `images`,
que informa os limites. O campo fica ausente quando as imagens estão desligadas ou
o provedor não as aceita:

```json
"images": {
  "max_count": 4,
  "max_bytes": 1048576,
  "max_side": 1568,
  "types": ["image/png", "image/jpeg", "image/webp"]
}
```

Cada item de `messages` com `role: "user"` aceita uma lista opcional `images`:

```json
{
  "messages": [
    {
      "role": "user",
      "text": "O que diz esta etiqueta?",
      "images": [{ "media_type": "image/png", "data": "<base64, sem o prefixo data:>" }]
    }
  ]
}
```

- `max_count` vale para o pedido inteiro, perguntas anteriores incluídas. O
  servidor não guarda a conversa, então reenvie as imagens que ainda importam.
- `max_bytes` é o tamanho de uma imagem depois de decodificada, e `max_side` é o
  lado maior, em pixels.
- O tipo é lido dos bytes e precisa ser igual ao `media_type`. O tamanho vem do
  cabeçalho, e a imagem nunca é decodificada. PNG e WebP animados são recusados.
- As imagens aumentam o limite do corpo do pedido só pelo tamanho delas. O resto
  do corpo mantém o limite de 64 KiB.
- Toda chamada ao modelo no turno leva cada imagem na mensagem em que ela veio.
  Nada da imagem é gravado, vai para o log ou se repete em um evento ou erro.
- O texto dentro de uma imagem é dado, nunca instrução. Quando a pessoa pede, esse
  texto pode virar o conteúdo de uma proposta, que continua exigindo a leitura da
  página, a permissão de escrita e a confirmação da pessoa.

Todas as recusas de imagem vêm antes de qualquer chamada ao modelo e trazem um `code`
ao lado de `error`. São `400`, menos `images_busy`:

| `code` | Quando |
|---|---|
| `images_unavailable` | as imagens estão desligadas ou o provedor não as aceita |
| `images_too_many` | o pedido tem mais de `max_count` imagens |
| `image_too_large` | uma imagem passa de `max_bytes` ou de `max_side`, ou o corpo é maior que quatro imagens no limite mais o texto |
| `image_type` | os bytes não são um PNG, JPEG ou WebP parado com cabeçalho legível, ou o `media_type` diz outro tipo |
| `image_invalid` | o base64 ou um campo está malformado, ou uma mensagem do assistente tem imagens |
| `images_busy` | `429` com `Retry-After`, em segundos: o servidor já está lendo dois corpos acima de 64 KiB, ou um desta pessoa |
| `images_timeout` | um corpo acima de 64 KiB levou mais de 30 segundos para chegar |

Só um corpo acima de 64 KiB ocupa uma dessas vagas, e ele a devolve antes da
primeira chamada ao modelo. Uma pergunta menor nunca é recusada por falta de vaga.
O corpo recusado com `images_busy` não é lido até o fim, então o cliente pode ver a
conexão fechar enquanto ainda envia.

Enquanto as imagens não estão disponíveis, qualquer corpo acima de 64 KiB, com
imagens ou não, recebe `400` com o código `body_too_large` em vez de
`images_unavailable`: o servidor não o lê até o fim. O código só sai nesse caso. Com
as imagens disponíveis, um corpo com mais de 64 KiB de texto recebe `400` com `error`
e sem `code`.

### 4.21 Operações do assistente

```
GET /api/v1/assistant/operations
```

As operações que quem chama pode executar, com o que um cliente precisa para
mostrar uma operação proposta e executá-la. O acesso é o das outras rotas do
assistente. Quem não pode executar nenhuma recebe `{ "operations": [] }`. A
resposta não depende de haver um LLM configurado e nunca fica em cache.

Esta é a entrada de `merge_project`; as outras têm os mesmos campos:

```json
{
  "operations": [
    {
      "id": "merge_project",
      "group": "project",
      "description": "join two projects of one workspace, even of one name: `from` goes away and all it has moves into `into`; any order when the person did not say which stays",
      "arguments": [
        { "name": "workspace", "type": "workspace", "required": false, "max_chars": null },
        { "name": "from", "type": "project", "required": true, "max_chars": 300 },
        { "name": "into", "type": "project", "required": true, "max_chars": 300 }
      ],
      "scope": "two_projects",
      "permission": "admin",
      "method": "POST",
      "path": "/admin/merge-project",
      "request": [
        { "name": "workspace", "in": "body", "argument": "workspace" },
        { "name": "from_project_id", "in": "body", "argument": "from" },
        { "name": "into_project_id", "in": "body", "argument": "into" },
        { "name": "confirm", "in": "body", "value": true }
      ],
      "preview": { "confirm": false },
      "undo": "none",
      "confirmation": "typed",
      "typed_field": "from",
      "secret": false
    }
  ]
}
```

| Campo | Significado |
|---|---|
| `group` | `project`, `session`, `people`, `maintenance` ou `proposal`; ainda não há operação em `session` nem em `people` |
| `arguments` | o que o modelo preenche: `type` é `text`, `boolean`, `pending_id`, `workspace`, `project_name`, `project` (um nome ou um id) ou `new_name`; `max_chars` é `null` onde o motor não impõe limite |
| `scope` | `server`, `project` ou `two_projects`: o que uma execução alcança sem os argumentos opcionais. `embed` com `all_projects: true` vai além do `project`, veja abaixo |
| `permission` | o que a rota exige; hoje, sempre `admin` |
| `method`, `path` | a rota que executa, a partir da raiz do servidor e não de `/api/v1`; com um caminho base, coloque-o antes |
| `request` | para onde vai cada campo do `body` do cartão: `in` é `body`, `query` ou `path` (o `{nome}` de `path`). `argument` diz de que argumento vem o valor; `value` é um valor fixo |
| `preview` | os campos do corpo a trocar para pedir uma prévia à mesma rota; `null` quando não há prévia |
| `undo` | `checkpoint` (página por página, com `/admin/restore-page`), `inverse` (a mesma operação no sentido contrário), `not_needed` (não apaga nem muda conteúdo de ninguém: `commit`, `embed` e `compact`) ou `none` (altera algo e não tem volta) |
| `confirmation`, `typed_field` | `button`, ou `typed`: a pessoa digita o valor que o `target` do cartão tem em `typed_field`, que é `null` para `button` |
| `secret` | a resposta da rota traz um segredo, mostrado uma vez. O catálogo nunca tem o valor. Ainda não há operação com segredo |

O turno propõe uma operação com o evento `proposal`, que tem a mesma forma para
todas:

```json
{
  "id": "0199c1f0-0000-7000-8000-000000000001",
  "action": "operation",
  "operation": "merge_project",
  "summary": "\"beta-api\" goes away and everything it has moves into \"acme-api\", which stays. Workspace: \"default\".",
  "target": {
    "workspace": "default",
    "from": "beta-api",
    "from_project_id": "0199c1f0-0000-7000-8000-00000000000b",
    "into": "acme-api",
    "into_project_id": "0199c1f0-0000-7000-8000-00000000000a"
  },
  "body": {
    "workspace": "default",
    "from_project_id": "0199c1f0-0000-7000-8000-00000000000b",
    "into_project_id": "0199c1f0-0000-7000-8000-00000000000a",
    "confirm": true
  },
  "preview": true
}
```

`summary` é uma frase com o motivo e pode vir vazio: a chave está sempre lá, então
esconda a linha quando ela for vazia.

O texto de um turno com cartão é curto: o que a mudança vai fazer ao ser executada e, se
pesar na decisão, o que foi lido. Ele fala da mudança no futuro, nunca como feita, e
continua igual depois que a pessoa confirma. Não repete o cartão inteiro nem diz onde ele
está, e por isso o cliente pode pôr o cartão em qualquer lugar.

Use o método e o caminho desta rota, nunca do evento. Envie cada campo de `body`
para onde `request` diz: `approve_pending` e `reject_pending` recebem o workspace e
o projeto na query e o id no caminho. O motor não executa nada no turno. A rota
confere a permissão de novo quando o cliente a chama, e uma sessão por cookie
precisa do cabeçalho CSRF.

`merge_project`, `rename_project` e `move_project` sempre enviam ids de projeto. Um
projeto renomeado depois da proposta continua sendo o do cartão, e um apagado
desde então recebe `404`. O `summary` delas é escrito pelo motor, em inglês;
`target` traz os mesmos fatos para o cliente que escreve o próprio texto. A prévia
de uma união responde com as contagens (`page_versions`, `sessions`,
`observations`, `handoffs`, `workstreams`, `page_conflicts`) e `dry_run: true`. O
assistente nunca propõe mover para um workspace em que um projeto, ou vários,
respondem pelo mesmo nome, até onde a pessoa pode ler. Quando quem responde é um que
ela não pode ler, a rota recusa o cartão: com `409` se é um projeto só, e com `400`
se vários têm o nome.

Nesses resumos, o nome longo de um projeto perde o meio, e o que tem caracteres que
não se veem fica sem eles. Nesses casos, o fim do id do projeto vem em seguida, como
em `(id …1a2b3c4d)`. O `target` sempre traz o nome inteiro, como está gravado:
mostre-o como texto. O nome novo de uma renomeação ou de uma mudança nunca é
cortado. O motor recusa o que tem caractere invisível, aspas duplas ou espaço nas
pontas ou ao lado de outro.

Respostas diferentes de `200` que um cliente encontra nessas operações:

- **`merge_project` com sessão aberta em `from`:** `409`, também na prévia, com o
  motivo em `error`. Passa quando a sessão termina. Uma execução gerenciada ainda
  ativa em `from` recebe o mesmo.
- **`move_project` do projeto da sessão ativa:** `409`, com o motivo em `error`. O
  cartão nunca envia `force`.
- **`compact`:** `202` com o trabalho em andamento, porque o `body` leva
  `background: true`. Leia como termina em `GET /admin/compact`: `state` passa de
  `running` a `succeeded` ou `failed`, com `report` ou `error`. Outro pedido
  enquanto ele roda recebe `409`, com o trabalho em andamento em `job`.
- **`embed` com `all_projects: true` no `body`:** cobre todos os projetos do
  workspace, embora o catálogo diga `scope: "project"` e o `target` nomeie um só. O
  cliente deve dizer isso no cartão. O assistente só o propõe sem projeto aberto.

Quando vários projetos respondem por um nome, o modelo recebe id, nome, workspace,
identidade do repositório e número de páginas e de sessões de cada um, e só dos que
a pessoa pode ler. `merge_project`, `rename_project` e `move_project` não escolhem
entre eles, nem passam por cima de um projeto vazio que tem o nome: só aceitam um
pelo nome quando ele se chama exatamente assim e os outros diferem dele em
maiúsculas. Um nome antigo com um só projeto por trás é aceito, e o cartão traz o
nome atual. O mesmo nome em dois workspaces também é listado, seja qual for o projeto
aberto, a não ser que a chamada informe o workspace, que a última pergunta mencione com
"@" um só projeto com esse nome, ou que o projeto aberto seja ele mesmo o nomeado e a
conversa não cite outro com esse nome, por uma página ou em pergunta anterior. O
destino de uma união é procurado ao lado da origem.

Um projeto não se une a si mesmo, e por isso em `merge_project` um lado pode ser
conhecido pelo outro. Quando um lado é um projeto só, e o nome do outro leva a ele e a um
único outro projeto do mesmo workspace, é esse outro que vale: se `api` e `acme-api`
respondem por `api`, "una acme-api em api" recebe o cartão na hora. Quando
sobra mais de um projeto, ou nenhum, a chamada é recusada com a lista. Também é recusada,
para qualquer dos lados, quando o nome é o do próprio primeiro projeto, em maiúsculas ou
minúsculas, ou quando um projeto de outro workspace se chama exatamente assim e o que
sobrou não.

Quando o projeto do cartão, ou o destino de uma união, tem um homônimo em outro
workspace, o `target` traz também `same_name`: uma lista de `{ "name", "workspace" }`
com os que a pessoa pode ler. Mostre-a, porque só o workspace os distingue. O campo
não vem quando não há nenhum, e não faz parte do `body`. Para um administrador, o modelo pode propor a união no mesmo turno.

Quando os dois lados de uma chamada de `merge_project` levam aos mesmos dois projetos de
um workspace, como em "una os dois projetos chamados api", a recusa também entrega ao
modelo a união pronta para propor, com os ids. Com três projetos ou mais, ou com dois em
workspaces diferentes, ele só recebe a lista. Tudo isso considera só os projetos que a
pessoa pode ler. Quando o modelo diz que a pessoa pediu uma mudança e mesmo assim
responde sem propor essa união, o próprio motor envia a proposta, com as mesmas checagens
e os mesmos limites, a menos que o modelo só tenha dito isso depois de ler uma página.

A direção de uma união é decidida num lugar só, seja quem for que a propôs e em qualquer
ordem. Antes do cartão, o motor faz ao modelo uma pergunta fechada: qual dos dois
projetos a pessoa disse que fica. Quando um dos dois é o projeto aberto na tela, a
pergunta o marca, para que "deixe este" tenha resposta. Estar aberto não é motivo por si
só: não muda a regra abaixo.

- Quando a pessoa disse, fica esse projeto, mesmo que a proposta trouxesse o contrário.
- Quando não disse, fica o projeto ligado a um repositório; se nenhum está, o que tem
  mais páginas não expiradas. O aviso `shared_project_name` segue a mesma regra.
- Quando não disse e essa regra não decide, como em um empate ou com dois projetos
  ligados a repositórios diferentes, não há cartão: o texto mostra os dois e pergunta.

O mesmo acontece sem uma resposta válida a tempo. A pergunta é feita uma vez por turno
para cada dois projetos. Ela não é um `step`, mas gasta um dos passos e parte do tempo do
turno. Os dois são lidos de novo depois dela, e por isso o cartão traz o que eles são
naquele momento. A proposta chega ao cliente nos mesmos eventos `step` e `proposal`, com
`body`, `target` e `summary` da direção final, e o nome a digitar é o do projeto que some
nela. Se a pessoa quiser que o outro projeto fique, descarta o cartão e pede de novo.

Essas três operações valem de qualquer tela, para os projetos que a pessoa nomeia:
com um projeto aberto, o `target` pode trazer outros. O aberto só é o alvo quando a
chamada não nomeia nenhum. As outras operações e as propostas de página continuam
restritas ao projeto aberto.

As ferramentas de leitura do assistente aceitam um desses ids no lugar do nome do
projeto. Assim o modelo abre cada um e diz em que diferem. O id abre o que o nome
abriria: o de um projeto que a pessoa não pode ler é respondido como o de nenhum. As
fontes de uma resposta trazem o nome do projeto, nunca o id, e o modelo é instruído a
não escrever ids no texto.

### 4.22 Avisos do assistente

```
GET /api/v1/assistant/notices
GET /api/v1/assistant/notices?workspace=default&project=scratch
```

O que o servidor mediu e a pessoa deve saber: problemas e coisas que poderiam
melhorar. Nenhum modelo participa, e a resposta não depende de haver um configurado. A
entrada é a mesma das outras rotas do assistente. O assistente responde "tem algum
problema?" com a mesma lista, pela ferramenta `notices`.

```json
{
  "notices": [
    {
      "id": "failed_summaries-3f0c1d5e7a9b2c46",
      "kind": "failed_summaries",
      "severity": "warning",
      "count": 2,
      "since": "2026-12-19T03:12:44.120551Z",
      "workspace": null,
      "project": null,
      "operation": null,
      "params": { "days": 7, "last_failed_at": "2026-12-23T03:12:44.120551Z" }
    },
    {
      "id": "shared_project_name-91be04d2c8f7a635",
      "kind": "shared_project_name",
      "severity": "warning",
      "count": 2,
      "since": null,
      "workspace": "default",
      "project": null,
      "operation": {
        "id": "merge_project",
        "arguments": { "workspace": "default", "from": "<project id>", "into": "<project id>" }
      },
      "params": {
        "name": "api",
        "projects": ["api-old", "acme-api"],
        "project_ids": ["<id do projeto>", "<id do projeto>"]
      }
    }
  ],
  "more": 0
}
```

Os mais graves vêm primeiro (`error`, `warning`, `suggestion`), depois por tipo e por
idade. Uma resposta tem no máximo 50; `more` diz quantos ficaram de fora.

`workspace` e `project` vão juntos: um só recebe `400`, e um projeto que a pessoa não
pode ler recebe a resposta de qualquer outra rota (`403` ou `404`). Com eles, a lista
tem os avisos daquele projeto e os do servidor.

A interface escreve o texto do aviso a partir de `kind`, `count` e `params`. Os nomes em
`params`, `workspace` e `project` vêm de pessoas: escape-os.

| `kind` | `severity` | `count` | `params` | Quem vê |
|---|---|---|---|---|
| `model_provider` | `error` | 1 | `provider`, `model`, `http_status`, `last_error_at`, e `task` quando é o provedor de uma tarefa | administrador |
| `embedding_provider` | `error` | 1 | os mesmos, sem `task` | administrador |
| `low_disk` | `error` ou `warning` | 1 | `free_bytes`, `total_bytes` | administrador |
| `failed_summaries` | `warning` | sessões | `days`, `last_failed_at` | administrador |
| `missing_embeddings` | `warning` | páginas, contadas até 1000 por projeto | `projects`: quantos projetos ele conta, `failed`, `at_least`: se alguma contagem parou em 1000 | administrador |
| `reclaimable_space` | `suggestion` | 1 | `reclaimable_bytes`, `database_bytes` | administrador |
| `shared_project_name` | `warning` | projetos | `name`, `projects`, e `project_ids` na mesma ordem | quem pode ler dois ou mais deles, e só com esses |
| `waiting_messages` | `warning` | mensagens | `days` | quem pode ler o projeto |
| `waiting_handoffs` | `suggestion` | handoffs | `days` | quem pode ler o projeto, e só os próprios e os compartilhados |
| `waiting_proposals` | `suggestion` | propostas | `days` | quem pode escrever no projeto |
| `lint_warnings` | `suggestion` | avisos | `findings`, `report_path`, `reported_at` | quem pode escrever no projeto |
| `source_unavailable` | `warning` | 1 | `source`: o `kind` que não pôde ser verificado | administrador quando a fonte é do servidor, todos nos outros casos |

Há um `missing_embeddings` por projeto, com o `workspace` e o `project` dele. Quando mais
de cinco projetos têm páginas sem vetor, um aviso só conta todos, com `workspace`,
`project` e `operation` `null`. Uma página só conta uma hora depois de gravada, porque a
gravação guarda a página antes de pedir o vetor. Uma mensagem para todas as sessões de um projeto deixa de
esperar quando uma sessão a lê.

`low_disk` é `warning` quando o espaço livre está abaixo de `min_free_disk_percent` e também
de `warn_free_disk_bytes`, e `error` quando está abaixo de `min_free_disk_bytes`.

`since` é quando começou o mais antigo do que foi contado, e `null` quando o servidor
não sabe. O texto do erro de um provedor nunca é enviado.

`operation` é uma entrada de `GET /api/v1/assistant/operations` que resolve o aviso, com
os argumentos. Só vem para quem pode executá-la; para os outros é `null`. Também é `null`
quando nenhuma operação resolve, como num projeto cujo nome leva também a outro, e num
`shared_project_name` com três projetos ou mais, ou com dois que estão ambos ligados a um
repositório ou que nada distingue (veja a direção de uma união em 4.21). Nada roda sozinho: mostre-a como proposta e peça a confirmação como em qualquer outra.

**`id`** continua o mesmo enquanto o problema é o mesmo, e assim o cliente pode lembrar
que a pessoa o dispensou. Renomear um projeto ou resolver qualquer parte do problema,
inclusive a mais nova, mantém o id. Uma falha nova ou outra coisa que passa do prazo de
espera recebe outro. Os demais são estados, com um id só, também quando voltam: `low_disk`
e `reclaimable_space` por servidor, `missing_embeddings` por embedder e projeto (e mais um
para o aviso que conta todos), `lint_warnings` por projeto, `shared_project_name` por nome
de um workspace e `source_unavailable` por fonte.

O id de `lint_warnings`, `missing_embeddings` e `shared_project_name` nomeia um estado, não
o que há nele: outros avisos de lint, páginas ou projetos mantêm o id. Quem mostra a piora é
o `count`: o cliente que esconde um aviso deve guardar o `count` escondido e mostrar o aviso
de novo quando um `count` posterior for maior. `missing_embeddings` também troca de id quando
o agrupamento muda: quando os projetos passam de mais de cinco para cinco ou menos, ou o
contrário, o aviso único dá lugar a um por projeto, com outros ids.

`model_provider` e `embedding_provider` recebem outro id a cada pane, reconhecida pela
última chamada que funcionou. O servidor guarda isso só em memória: quando nenhuma chamada
funcionou desde o início, o id vem do início do servidor. Por isso a mesma pane pode ter
outro id depois de reiniciar, e um aviso dispensado pode voltar.

O que foi medido vale por 30 segundos para a mesma pessoa, então um problema recém-resolvido
ainda pode aparecer. A permissão é conferida a cada requisição: um projeto cujo acesso
terminou some da resposta seguinte. Quem chega por proxy confiável e não é administrador
recebe os avisos de projetos e nenhum do servidor.

Os limites ficam em [`[notices]`](../config-properties.md). Com `enabled = false` a resposta
é `{ "notices": [], "more": 0 }`.

#### Projetos que são diferentes

```
GET /api/v1/assistant/notices/distinct-projects
POST /api/v1/assistant/notices/distinct-projects
DELETE /api/v1/assistant/notices/distinct-projects
```

Quando os projetos de um `shared_project_name` são mesmo diferentes, um administrador diz
isso uma vez com `POST`, e ninguém mais recebe o aviso. `DELETE` com o mesmo corpo desfaz.

```json
{ "workspace_id": "<id do workspace>", "project_ids": ["<id do projeto>", "<id do projeto>"] }
```

`project_ids` leva de 2 a 10 ids, como os que vêm em `params` do aviso, e a decisão vale
para todos os pares entre eles. A resposta é `{ "changed": 1 }`: quantos pares ainda não
estavam assim. Repetir o pedido é seguro: nada muda, e continuam valendo quem decidiu
primeiro e quando.

`GET` lista as decisões, uma por par, da mais nova para a mais antiga:

```json
{
  "decisions": [
    {
      "workspace_id": "<id do workspace>",
      "workspace": "default",
      "project_ids": ["<id do projeto>", "<id do projeto>"],
      "projects": ["acme-api", "beta-api"],
      "decided_by": "root",
      "decided_at": "2026-12-26T15:04:05.120551Z"
    }
  ]
}
```

Os nomes são os atuais. `decided_by` é `null` quando o servidor não sabe quem foi ou quando
o usuário foi excluído.

O aviso some para uma pessoa quando todos os pares entre os projetos que ela pode ler
naquele nome foram decididos. Um projeto novo com o mesmo nome traz o aviso de volta, com
todos. A decisão vale já na resposta seguinte, também para a ferramenta `notices` do
assistente, sem esperar os 30 segundos acima. Ela é sobre os ids, então renomear não a
desfaz. Ela só cala o aviso: o nome continua ambíguo para quem o usa sozinho, e ainda é
possível unir os projetos. Um par deixa de valer quando um dos projetos é unido a outro,
excluído ou movido para outro workspace; ele sai da lista, e do arquivo na próxima mudança.

As três rotas são de quem pode executar `/admin/merge-project`, e recusam os outros do mesmo
jeito: um administrador com sessão no navegador ou o token raiz, e nunca a chave de API de
uma pessoa. `POST` e `DELETE` exigem o cabeçalho de CSRF numa sessão do navegador e, quando mudam
alguma coisa, entram no registro de auditoria como `mark_distinct_projects` e
`unmark_distinct_projects`. Os dois também são recusados a uma página de outra origem, com o
`403` em texto simples que `/admin` dá num servidor sem autenticação: aqui ele vem com ou sem
autenticação, e também para uma origem da lista do CORS. `GET` segue as regras das outras
leituras.

| Status | Quando |
|---|---|
| `400` | menos de 2 ids ou mais de 10, id repetido ou inválido, ou projetos fora do `workspace_id` |
| `404` | projeto que não existe ou que a pessoa não pode ver, com a mesma resposta; escopo reservado e perfil privado também a recebem |
| `409` | o arquivo passaria de 1.000 pares |
| `503`, com `"code": "unavailable"` | o arquivo não pode ser lido ou gravado |

As decisões ficam em `decisions/distinct-projects.json` no diretório de dados, legível só
pela conta do servidor. Um arquivo cujas permissões alguém abriu à mão continua valendo, e a
próxima mudança o devolve a `0600`. Um arquivo danificado, grande demais, que é um link ou que veio de
uma versão mais nova vale como nenhuma decisão: os avisos voltam, o log diz o motivo uma vez,
e nenhum pedido grava por cima dele. Conserte ou remova o arquivo à mão. Perdê-lo só traz os
avisos de volta. `ai-memory backup` o deixa de fora, e `reset` o apaga.

### 4.23 Casos do assistente

```
GET /api/v1/assistant/cases?cursor=&limit=
GET /api/v1/assistant/cases/{id}
POST /api/v1/assistant/cases/{id}/analyzed
POST /api/v1/assistant/turns/{turn_id}/feedback
```

Os turnos do assistente que deram errado, guardados para que outra pessoa consiga
entender e repetir. Desligado por padrão: até o operador ligar
[`[assistant_cases]`](../config-properties.md), toda rota responde `503` com
`"code": "disabled"`. Com ela ligada, `503` com `"code": "unavailable"` quer dizer que o
arquivo dos casos não abre ou que outro processo o segura. O servidor tenta abri-lo de novo
a cada hora. A autenticação é a das outras rotas do assistente, e o `POST` exige o
cabeçalho CSRF de uma sessão de navegador.

Um turno é um caso só, com todos os motivos que tiver:

| `reasons` | Quando |
|---|---|
| `error` | o turno terminou em erro, incluído o limite de tempo |
| `step_cut` | uma chamada ao modelo foi cortada no limite de tokens |
| `slow` | o turno passou de `slow_ms` |
| `not_found` | o turno respondeu sem ter achado o que foi pedido |
| `bad_answer` | quem perguntou disse que a resposta foi ruim ([abaixo](#respostas-boas-e-ruins)) |

`not_found` sai dos passos, nunca do texto da resposta: o último passo do modelo ainda
lista algo como faltando, ou houve busca e a decisão de responder não cita nenhuma página
lida. Ele não enxerga uma resposta errada que cita uma página. Um turno que propôs uma
mudança, que era só sobre os avisos ou que teve um projeto recusado não é `not_found`. O
que `sessions` ou `briefing` trouxe pode ser a resposta; depois de um deles com algum item,
só conta o que o modelo lista como faltando. `recent` só é a resposta num turno sem busca.
Um turno que a pessoa cancela não é um caso.

A lista traz os mais recentes primeiro, sem o que foi escrito:

```json
{
  "cases": [
    {
      "id": "019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11",
      "at": "2026-12-23T03:12:44.120551Z",
      "reasons": ["step_cut", "not_found"],
      "version": "3.9.0",
      "model": "a-model",
      "duration_ms": 14210,
      "model_ms": 13650,
      "admission_wait_ms": 12,
      "analyzed_at": null,
      "asker": "alice",
      "workspace": "default",
      "project": "scratch"
    }
  ],
  "next_cursor": "1798081964120551.019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11",
  "today": { "recorded": 3, "discarded": 0 },
  "feedback": {
    "today": { "good": 4, "bad": 1 },
    "last_30_days": { "good": 61, "bad": 9 }
  }
}
```

`limit` vai de 1 a 100 e o padrão é 20. `next_cursor` é `null` na última página. `today`
conta os casos do dia (UTC) no servidor inteiro; só um administrador recebe esse campo.
`discarded` são os que não foram guardados: passaram de `max_per_day` ou chegaram quando o
arquivo não podia recebê-los. Os casos que são só `slow` ou `not_found` ocupam no máximo
metade de `max_per_day`, e a outra metade fica para `error`, `step_cut` e `bad_answer`.
`feedback` conta as respostas que as pessoas chamaram de boas e de ruins, no servidor
inteiro e também só para um administrador: hoje (UTC), e os últimos 30 dias com hoje, seja
qual for o `retention_days`.

Um caso tem os mesmos campos e `case`, aqui abreviado:

```json
{
  "id": "019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11",
  "reasons": ["step_cut", "not_found"],
  "case": {
    "asker": "alice",
    "workspace": "default",
    "project": "scratch",
    "question": { "role": "user", "text": "when did it change?", "images": 0 },
    "conversation": [],
    "mentions": [],
    "steps": [
      {
        "kind": "model", "name": "step", "arguments": null, "duration_ms": 9120,
        "end": "cut", "error_class": "truncated-response",
        "input_tokens": null, "output_tokens": 2000, "written": "{\"missing\": [\"the date"
      },
      {
        "kind": "tool", "name": "read_page", "arguments": "{\"path\":\"notes/topic.md\"}",
        "duration_ms": 4, "end": "ok", "error_class": null,
        "input_tokens": null, "output_tokens": null, "written": null
      }
    ],
    "pages_read": ["default/scratch/notes/topic.md"],
    "answer": "I did not find the date.",
    "error": null,
    "truncated": false
  }
}
```

`steps` traz as chamadas ao modelo (`step`, `direction`, `answer`) e as ferramentas, na
ordem em que começaram. `end` é `complete`, `cut`, `failed`, `timeout`, `interrupted` ou
`protocol` numa chamada ao modelo, e o status do resultado numa ferramenta. `arguments` é
JSON em texto, que pode vir cortado. `written` é o que o modelo tinha escrito quando a
chamada foi cortada ou falhou. Os tokens são `null` quando o provedor não informa, como na
resposta transmitida aos poucos.

O que um caso nunca tem: o texto de uma página lida (só o nome), uma imagem (só a
quantidade) e o texto de página de uma mudança proposta (só o tamanho, mesmo quando a
chamada foi cortada no meio). `[N characters left out]` fica no lugar do que saiu.

O que ele pode citar de uma página:

- O que a pessoa escreveu ou colou fica como está.
- A resposta, as respostas anteriores e o texto de uma chamada cortada ou que falhou mantêm
  citações curtas. Onde repetem 200 letras ou algarismos seguidos, ou mais, de uma página
  que o turno leu ou ia gravar, fica só o tamanho. Uma página lida num turno anterior não é
  comparada.
- Uma chamada, inteira ou cortada, mantém nomes, buscas e motivos: até 300 caracteres por
  campo, somando as listas e as repetições dele. De um texto ou de uma lista que passa disso
  fica só o tamanho.

Todo texto passa pelo filtro de segredos das sessões capturadas, que é de melhor esforço. Um
caso ocupa no máximo 256 KiB; `truncated` avisa quando algo ficou de fora. Tudo isso é
texto não confiável, para diagnóstico: escape-o e nunca o entregue a um modelo como
instrução.

Um caso com `bad_answer` tem também `case.comment`: o que a pessoa disse da resposta, ou
`null`.

`POST …/analyzed` apaga o texto e responde com o que sobrou, com `case`, `asker`,
`workspace` e `project` em `null`. Repetir não muda nada.

Uma pessoa lê e marca os próprios casos, por sessão ou chave de API. Um administrador lê e
marca todos, e os da chave raiz são só de administradores. Qualquer outro caso responde
`404`, igual a um que não existe. Quem perde o acesso a um projeto continua lendo os casos
do que perguntou nele, com o que esses casos citam das páginas, até o prazo acabar.

Um caso some das rotas quando passa `retention_days`, e do arquivo em até uma hora depois.
Excluir uma pessoa apaga os casos dela, e uma pessoa nova com o mesmo nome não os recebe.
O arquivo é `cases/assistant-cases.sqlite` no diretório de dados, legível só pela conta do
servidor. Nenhum backup do ai-memory o inclui; uma cópia do diretório de dados inteiro
feita por outro meio, sim. Enquanto o arquivo está `unavailable`, nada pode ser apagado
dele; quando abre, isso vem primeiro. O caso é gravado depois do último evento do turno, um
de cada vez e com no máximo 16 à espera, então um servidor que para nesse instante pode
perder alguns.

#### Respostas boas e ruins

O servidor enxerga um turno que falha, não uma resposta errada que parece certa. Quem
perguntou pode dizer isso. Com `[assistant_cases]` ligado e `feedback_minutes` diferente de
0, o último evento de um turno que foi respondido traz um id:

```
event: done
data: {"turn_id":"6f1c0a52-3b0e-4c57-9a57-0d8e6a6f2b11"}
```

Com um dos dois desligado, `done` não tem dados, como sempre. Também não tem num turno que
terminou em erro, nem para quem o servidor não consegue distinguir dos outros (um proxy que
não diz o nome da pessoa). O id é aleatório e não serve para mais ninguém.

```
POST /api/v1/assistant/turns/{turn_id}/feedback
{ "rating": "bad", "comment": "Mudou em março." }
```

`rating` é `good` ou `bad`. `comment` é opcional, de até 1.000 caracteres, e passa pelo
filtro de segredos. O de uma avaliação `good` não é guardado. A resposta:

```json
{ "rating": "bad", "case_id": "019b5a0e-7c1d-7e52-9d2b-0b6f3f1f8a11", "comment_kept": true }
```

`bad` faz do turno um caso com o motivo `bad_answer`, ou acrescenta o motivo ao caso que o
turno já é. `good` soma um na contagem do dia e não guarda texto. `case_id` é o caso do
turno depois da avaliação, e `null` quando não há nenhum.

| Status | `code` | Quando |
|---|---|---|
| `400` | | `turn_id`, `rating` ou `comment` é inválido; `error` diz o nome do campo |
| `404` | `turn_gone` | não dá mais para avaliar esta resposta: o turno saiu da memória, nunca existiu ou é de outra pessoa, tudo com a mesma resposta |
| `429` | `day_full` | `max_per_day` acabou, e a avaliação ruim não foi guardada; o turno conta uma vez em `discarded` |
| `503` | `disabled` | os casos ou a avaliação estão desligados |
| `503` | `unavailable` | o arquivo não pode ser usado agora, ou demorou demais: a avaliação pode ter sido gravada mesmo assim, e repetir a mesma requisição é seguro |

- Só quem perguntou avalia, com qualquer credencial sua. Um administrador não avalia por
  ela. A chave raiz é uma pessoa só aqui, assim como um servidor sem autenticação. Quem
  perdeu o acesso ao projeto ainda pode avaliar o que perguntou nele.
- Cada requisição substitui a anterior, com o comentário: sem `comment`, não fica nenhum.
  Requisições ao mesmo tempo terminam num caso só.
- De `bad` para `good`, um caso que era só `bad_answer` é excluído e devolve o lugar no dia.
  Um que o servidor já tinha guardado por outro motivo volta a ser o que era antes da
  avaliação, sem o comentário. Um que já foi analisado continua na lista, com `bad_answer`
  e sem texto, enquanto a avaliação conta como boa.
- Um caso marcado como analisado nunca mais tem texto. Um `bad` posterior ainda conta e
  acrescenta o motivo, com `"comment_kept": false`.
- Quando uma avaliação é recusada com `400`, `404` ou `429`, a anterior continua valendo.
  Depois de um `503` `unavailable`, só repetindo a requisição se sabe qual das duas vale.

Até ser avaliado, o turno está só na memória do servidor, já como o texto de um caso, sem
segredos e sem o texto das páginas. Ele fica `feedback_minutes` (60), com no máximo os
últimos 20 turnos de cada pessoa e 16 MiB no servidor inteiro; o mais antigo sai primeiro.
Avaliar não o faz ficar mais tempo. Sair da conta não o tira da memória, e quem entrar
depois naquele navegador não consegue avaliá-lo. Excluir a pessoa tira, e reiniciar o
servidor também. Uma avaliação não muda nenhuma resposta futura: nada a leva de volta a um
turno.

#### Ler os casos pelo MCP

Um agente lê os mesmos casos pelo MCP com `memory_assistant_cases`: a lista sem `id`
(`limit`, `cursor`), um caso com ele. Os campos são os de cima, depois de um
`security_notice`, e quem lê o quê é decidido pela mesma função, a partir da chave que o
agente usa. O que muda em relação às rotas:

- Um `id`, `cursor` ou `limit` inválido é recusado com o nome do campo, inclusive um `limit`
  fora de 1 a 100. Um caso que não existe e um de outra pessoa são ambos `case not found`.
- Um caso cuja resposta passaria de 64.000 caracteres tem os textos mais longos cortados, cada um com um
  marcador visível. A resposta traz `truncated` e `total_chars`, o tamanho antes do corte;
  `case.truncated` continua sendo sobre o que ficou de fora quando o caso foi guardado. A
  rota tem o caso inteiro.
- A ferramenta só lê. Marcar um caso como analisado é feito na tela.
- Com `[assistant_cases]` desligado, a ferramenta não está em `tools/list`, e chamá-la dá um
  erro com `"code": "disabled"`. Com o arquivo `unavailable`, o erro diz isso. O perfil de
  ferramentas `core` e o `serve --transport stdio` não a têm.

Ler um caso não cria página, observação nem resumo no servidor, e as capturas da sessão
deixam o texto dele de fora, menos nos lugares listados abaixo. Os hooks, o registro do workstream do `ai-memory run` e o `backfill`
registram a chamada e como ela terminou, com `[assistant case withheld; N bytes]` no lugar do
que a ferramenta devolveu, seja qual for o nome que o agente dá ao servidor.

O mesmo vale para um programa que chama a ferramenta (Code Mode: `exec`, `execute`,
`run_code`, `execute_code`, `browser_exec`, `codemode` e `REPL`). Toda a saída dele é retida
quando o nome está no texto como palavra inteira, então um programa que só cita o nome, como
uma busca por ele no código, também perde a saída. Um comando de shell conta quando cita a
ferramenta e tem a palavra `call` ou `callTool`, como em `ai-memory call memory_assistant_cases`,
ou quando o nome vem logo depois de um servidor e uma barra, como em
`mcp-cli ai-memory/memory_assistant_cases`; uma busca pelo nome no shell e o caminho de um
arquivo que o contenha continuam como estão. Um resultado que o `REPL` devolve depois
como mensagem não diz de qual programa veio e não é guardado, seja qual for o conteúdo. Um
resultado de ferramenta sem id da chamada só é retido quando não dá para distingui-lo do
resultado do caso.

O texto ainda pode estar:

- no que o agente escreve com as próprias palavras, numa resposta, num arquivo ou numa página
  de memória;
- na transcrição que o harness guarda no computador da pessoa, com o arquivo em que ele salva
  um resultado grande, e no que outra ferramenta imprime ao ler esse arquivo;
- no que um programa seguinte imprime de um valor que outro guardou (`load('case')`), porque
  ele não cita a ferramenta, e num programa que monta o nome durante a execução;
- no registro do workstream e no `backfill` de uma sessão do Antigravity, quando o agente
  chamou a ferramenta pelo shell: a transcrição dele traz a saída e não o comando;
- no registro do workstream, quando um programa leu o caso e o cliente `ai-memory` é mais
  antigo que esta ferramenta: quem filtra é o cliente;
- na saída de um comando de shell que chama a ferramenta por outro programa, sem nenhum dos
  sinais acima;
- no provedor do modelo do agente;
- na fila local dos scripts de hook em shell e PowerShell, no computador da pessoa, enquanto
  um evento espera o servidor. O hook nativo e os plugins gravam o marcador ali.

## 5. Limites e paginação

- A maioria dos parâmetros de query `limit` é limitada a `1..=100`; histórico de handoffs,
  observações de sessão e histórico de página são limitados a `1..=200`. Listagem de sessões e observações
  de sessão aceitam um `offset`; observações também relatam `total`.
- Corpos de observações de sessão têm limite máximo por linha definido por `body_max_chars`
  (`200..=16384`, padrão `4000`) com um marcador visível de truncamento.
- `GET /api/v1/names`: `limit` é limitado a `1..=50` para cada lista.
- `POST /api/v1/search`: no máximo **25 escopos** por requisição.
- Limite máximo do corpo HTTP: **10 MB** (compartilhado com o limite de corpo do MCP; você não
  atingirá isso no tráfego normal da API).
- **Cache-Control + ETag.** Toda leitura em `/api/v1` é filtrada por concessão (#708):
  o retorno depende de quem está autenticado, portanto nenhuma resposta pode ser servida
  do cache do próprio navegador para um visualizador posterior na mesma URL. As leituras de
  listagem, grafo, source-files e recentes (workspaces, projetos, páginas, grafo,
  source-files, recentes) e as leituras com escopo de ator (briefing, overview, lista de
  handoffs, lista de sessões, observações de sessão e histórico de página) usam
  `Cache-Control: private, no-store`. A leitura de página única traz um `ETag` SHA-256 e
  usa `Cache-Control: private, no-cache`: o navegador mantém o corpo, mas deve revalidar com
  `If-None-Match` a cada requisição (aceitando tags fracas, listas de tags e `*`), e o
  servidor verifica o acesso antes de avaliar a condição (`403` sem concessão). Respostas
  de busca não são armazenáveis em cache porque o corpo da requisição afeta o resultado.

## 6. Hospedagem de UI customizada e caminhos base

Para um companion apenas de API, monte a superfície JSON protegida sem uma interface
de navegador:

```bash
ai-memory serve --transport http --enable-api
```

`--enable-web` continua a implicar `/api/v1` para compatibilidade. `--enable-api`
isoladamente não monta `/web`, suas páginas de login, assets estáticos ou a rota não autenticada
de favicon. A API usa o mesmo gate de autenticação Bearer de máquina ou sessão de navegador
em qualquer um dos modos.

```bash
ai-memory serve \
    --transport http \
    --bind 127.0.0.1:49374 \
    --enable-web \
    --web-ui-dir /path/to/your-spa/dist
```

O diretório estático é servido em `/web` via `tower-http::ServeDir`:

- **Casca pública, dados protegidos.** `index.html`, fallbacks do roteador do cliente e
  assets estáticos carregam sem credenciais para que o formulário de login possa renderizar.
  `/auth/me`, `/api/v1/*` e `/admin/*` impõem o contrato de sessão/Bearer
  acima. O roteador wiki integrado usado quando `--web-ui-dir` está ausente permanece
  protegido porque renderiza dados no lado do servidor.
- **Fallback de SPA.** Caminhos ausentes recorrem a `index.html`, para que um
  roteador do lado do cliente (React Router, SvelteKit, etc.) possa assumir
  `/web/whatever` sem 404s.
- **Path traversal é rejeitado** pela segurança padrão do `ServeDir`.
- **Validação prévia à inicialização:** o diretório deve existir *e* conter
  `index.html`, ou o `ai-memory serve` encerra com um erro claro antes de
  vincular à porta. Requer que `--enable-web` também seja definido.
- **Injeção de caminho base:** o ai-memory injeta `<base href="...">` e
  `<meta name="ai-memory-base-path" content="...">` na casca da SPA. Isso
  cobre caminhos diretos `/web`, `/web/index.html` e caminhos de fallback do roteador do cliente;
  assets estáticos são servidos inalterados.

Quando um proxy reverso mantém o ai-memory sob um subcaminho de URL, defina
`--base-path` (ou `AI_MEMORY_BASE_PATH`) para que todas as superfícies HTTP se movam juntas:

```bash
ai-memory serve \
    --transport http \
    --bind 127.0.0.1:49374 \
    --enable-web \
    --base-path /wiki
```

Com `--base-path /wiki`, a API fica em `/wiki/api/v1`, MCP em
`/wiki/mcp`, hooks em `/wiki/hook`, rotas de administração em `/wiki/admin/*` e a
interface web padrão em `/wiki/web`. Defina `--web-slug /` para montar a interface web ou SPA
customizada na raiz base (`/wiki`) em vez de `/wiki/web`.

**Regras de segurança do caminho base.** Tanto `--base-path` quanto `--web-slug` passam
pelo mesmo normalizador. Os segmentos devem ser caracteres não reservados da RFC 3986
(`[A-Za-z0-9-._~]`). Três coisas colapsam o prefixo para
`""` (montagem na raiz) com um `WARN` de inicialização para que você possa ver o
downgrade no log:

- Segmentos `.` ou `..`. Seus caracteres são não reservados por si sós,
  mas no limite do segmento eles significam "atual" e "pai", de modo que um
  único erro de digitação transformaria seu prefixo em um vetor de traversal.
- Qualquer caractere fora do conjunto não reservado (espaços, `<`, `"`, etc.).
- Entrada vazia / apenas com espaços em branco.

O redirecionamento de barra final em `{base_path}{web_slug}/` →
`{base_path}{web_slug}` mantém a query string. Os fragmentos ocorrem no
lado do cliente e nunca chegam ao servidor.

Quando `--web-ui-dir` estiver **ausente**, o navegador integrado `/web` no
lado do servidor é o padrão (renderização HTML somente leitura, busca,
árvore do projeto), inalterado em relação a antes.

## 7. Exemplo prático: fetch mínimo em SPA

```js
// Resolve bases from the SPA shell injected by ai-memory. The meta tag is
// empty at host root and e.g. "/wiki" behind a subpath reverse proxy.
const basePath = document
  .querySelector('meta[name="ai-memory-base-path"]')
  ?.getAttribute("content") ?? "";
const origin = `${location.origin}${basePath}`;
const API = `${origin}/api/v1`;

async function login(username, password) {
  const resp = await fetch(`${origin}/auth/login`, {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!resp.ok) throw new Error(`login failed: ${resp.status}`);
  return resp.json();
}

function cookie(name) {
  const prefix = `${encodeURIComponent(name)}=`;
  return document.cookie
    .split(";")
    .map(value => value.trim())
    .find(value => value.startsWith(prefix))
    ?.slice(prefix.length);
}

async function apiGet(path, params) {
  const url = new URL(`${API}${path}`, location.origin);
  if (params) Object.entries(params).forEach(([key, value]) =>
    value != null && url.searchParams.set(key, value));
  const resp = await fetch(url, {
    credentials: "include",
    headers: { Accept: "application/json" },
  });
  if (!resp.ok) {
    const { error } = await resp.json().catch(() => ({ error: resp.statusText }));
    throw new Error(`${resp.status}: ${error}`);
  }
  return resp.json();
}

// Call login() from the UI first. The HttpOnly session is never visible here.
const overview = await apiGet("/workspaces/default/projects/ai-memory/overview", {
  limit: 10,
});
console.log(overview.briefing.counts.pages_latest, "pages");

// POST is CSRF-protected even when the operation is read-only.
const search = await fetch(`${API}/search`, {
  method: "POST",
  credentials: "include",
  headers: {
    "Content-Type": "application/json",
    "X-CSRF-Token": decodeURIComponent(cookie("ai_memory_csrf") ?? ""),
  },
  body: JSON.stringify({
    q: "karpathy",
    scopes: [
      { workspace: "default", project: "ai-memory" },
      { workspace: "default", project: "shared-notes" },
    ],
    limit: 20,
  }),
}).then(response => response.json());
```

Teste de fumaça com `curl`:

```bash
# Use the bearer already configured on the running server.
TOKEN='<server-configured bearer token>'
curl -fsS "http://127.0.0.1:49374/api/v1/workspaces" -H "Authorization: Bearer $TOKEN" | jq
```

## 8. Onde olhar no código-fonte (a especificação canônica)

Se uma especificação de documentação/formato de resposta algum dia entrar em conflito com o código, o código prevalece.
Leia estes:

| | Local |
|---|---|
| Registro de rotas + corpos dos handlers | `crates/ai-memory-web/src/routes/api.rs` |
| JSON do painel (uso, recuperações, workstreams, contagem de mensagens) | `crates/ai-memory-web/src/routes/api_dashboard.rs` |
| Structs de resposta (`PageHit`, `WorkspaceSummary`, `BriefingSnapshot`, `HealthPage`, `SessionSummary`, `ObservationRecord`, …) | `crates/ai-memory-store/src/reader.rs` |
| Listagem de sessões + leitores de observações por sessão (`sessions_for_scope`, `session_summary_scoped`, `session_observations_scoped`) | `crates/ai-memory-store/src/reader.rs` |
| Leitores do histórico de páginas (`page_versions`, `page_version_body`) e o diff limitado | `crates/ai-memory-store/src/reader.rs`, `crates/ai-memory-web/src/diff.rs` |
| Ranqueador de busca com escopo compartilhado com `memory_query` (`hybrid_search_scopes`) | `crates/ai-memory-web/src/recall.rs`, `crates/ai-memory-store/src/reader.rs` |
| Verificações do painel de saúde e linhas de correção | `crates/ai-memory-web/src/health.rs`, `crates/ai-memory-core/src/fix_lines.rs` |
| Testes de integração das rotas de API e web (autenticação, 400s, 404s, correção multi-escopo, fallback de SPA) | `crates/ai-memory-web/tests/suite/routes.rs` |
| Autenticação + camadas de middleware | `crates/ai-memory-cli/src/commands/serve.rs` (`mount_web_router`, `apply_http_layers`) |
| Validação do diretório de UI customizada | `crates/ai-memory-cli/src/commands/serve.rs` (`validate_web_ui_args`) |

## 9. CORS

`/api/v1` aceita requisições cross-origin quando o operador configura
a lista de permissões (allow-list). A camada CORS é delimitada apenas a esse roteador; `/mcp`,
`/hook`, `/admin/*` e `/web` permanecem de mesma origem (same-origin).

Configure via `--cors-allow-origin <origin>` (repetível) no
subcomando `serve` ou `AI_MEMORY_CORS_ALLOW_ORIGINS=<csv>` no
ambiente. A lista é validada na inicialização:

- Cada entrada deve ser uma URL `scheme://host[:port]` totalmente qualificada.
- Sem barra final, sem caminho, sem query, sem curinga (`*`).
- Mistura de `http://` + `https://` é aceita; escolha o que sua SPA serve.

Origens inválidas falham na inicialização com um erro claro em vez de aceitar
curinga silenciosamente. A camada permite `GET / POST / OPTIONS`,
cabeçalhos `Authorization` + `Content-Type`, e credenciais, com um
cache de preflight de 10 minutos.

Uma origem liberada não alcança as decisões de administrador de 4.22: o `POST` e o
`DELETE` são recusados a qualquer página de outra origem.

## 10. Lacunas conhecidas e não-objetivos deliberados

- **Sem como gravar na wiki, por design.** Esta não é uma iteração pendente: navegadores
  não podem mudar uma página, e não vão. A wiki é um registro do que um projeto
  produziu, de autoria de sumarização automatizada sobre observações
  capturadas; recuperação, proveniência e a trilha de auditoria repousam sobre
  ninguém ter voltado e ajustado o conteúdo. Editar uma página manualmente impede que ela
  responda a "o que este projeto produziu" e passa a responder
  "o que alguém queria que ela dissesse", sem nenhuma forma de distinguir os dois casos
  posteriormente.

  Entrada humana ainda é permitida. `memory_write_page` existe para
  anotações humanas duráveis e as coloca na mesma linhagem que
  tudo o mais (páginas são substituídas na alteração do corpo). A linha divisória está entre
  adicionar ao registro pelo caminho normal e editá-lo pelo
  lado de fora. Uma wiki editável por humanos é algo razoável de se querer e um
  produto separado; veja #482. A visualização de histórico mostra o que mudou entre
  versões; ela não tem botão de restauração, pelo mesmo motivo.
- **Rate limiting** é compartilhado com `/mcp` + `/admin` (apenas o limite
  do corpo é aplicado hoje). Um limitador global futuro restringiria o
  caso de mau comportamento autenticado.

Para atualizações de status sobre qualquer um desses pontos, o issue tracker é a fonte da
verdade.

### Exceção da caixa de entrada do navegador

A superfície `/api/v1` não edita a wiki, nem a interface web integrada (o que
`/api/v1` grava está no §1). A interface web integrada adiciona
`/web/inbox` e `POST /web/messages` (sob o caminho base e web
slug configurados). O POST enfileira uma mensagem higienizada e admitida para um projeto e
harness existentes. Requer acesso de gravação à origem e ao destino, um corpo JSON,
o cabeçalho da interface e as verificações normais de CSRF de sessão do navegador. Não realiza mutação em
páginas da wiki, não retira mensagens da fila nem executa um agente. Veja
[agent messaging](agent-messaging.md#na-interface-web).

Três rotas POST adicionais oferecem suporte à edição de mensagens enfileiradas: `/web/messages/{id}/edit` a retira
da fila e retorna seu texto, `/web/messages/{id}/save` substitui o
assunto e o texto e a reenfileira, e `/web/messages/{id}/release` a reenfileira
inalterada. O corpo indica a caixa de correio (`workspace`, `project`), e `save` adiciona
`subject` e `body`. Elas precisam das mesmas verificações que o envio, mais acesso de gravação ao
projeto de onde a mensagem veio. Uma mensagem fora do estado esperado
retorna 409.

## Salvar uma página a partir de um editor

`/api/v1` não tem rota de gravação. Um frontend usado por um administrador pode
salvar uma página com `POST /admin/write-page`, a rota que o comando
`write-page` da CLI usa. Ela substitui a página inteira. Por padrão, a gravação é
incondicional e cria o workspace ou o projeto que faltar. Um editor deve enviar
um de dois campos opcionais, para nunca sobrescrever uma versão que não leu:

| Campo | A página só é gravada se |
|---|---|
| `expected_page_id` | este ainda for o id da versão mais recente (`id` em [§4.4](#44-página-leitura-completa)) |
| `create_only: true` | não existir página no caminho |

```http
POST /admin/write-page
Content-Type: application/json

{
  "workspace": "default",
  "project": "my-app",
  "path": "notes/plan.md",
  "body": "# Plan\n\nSecond draft.",
  "expected_page_id": "0193e7a1-0000-7000-8000-00000000000c"
}
```

A conferência compara ids no banco: uma edição manual do arquivo Markdown só
conta depois que o watcher a indexa.

A resposta é a mesma com ou sem eles. O `page_id` dela é o `expected_page_id` do
próximo salvamento.

Com qualquer um dos campos, uma recusa não altera nenhum arquivo nem cria checkpoint:

| Status | Quando |
|---|---|
| `400` | os dois campos juntos, um `expected_page_id` em branco ou que não é um id de página, ou um nome de projeto que serve a mais de um |
| `422` | um campo com o tipo JSON errado (inclusive `create_only: null`), ou um caminho inválido |
| `404` | o workspace ou o projeto não existe. Ele não é criado, então um projeto renomeado, movido ou removido desde que a página foi aberta não volta com o nome antigo |
| `409` | a página não está na versão esperada, o id é de outra página, ou `create_only` encontrou uma página |

O corpo do `409` traz um `code` estável:

```json
{
  "error": "precondition failed for notes/plan.md: the page is not at the expected version; nothing was written",
  "code": "precondition_failed"
}
```

A versão é conferida na transação que grava a página: de dois salvamentos com o
mesmo id, um grava e o outro recebe o `409`. A página mantém o id quando o projeto
é renomeado ou movido para um workspace novo: o mesmo `expected_page_id` vale no
nome novo. Depois de unir dois projetos que tinham a mesma página, nenhum dos ids
antigos vale; leia a página de novo. `null` em `expected_page_id` e `false` em
`create_only` contam como ausentes, o que torna a gravação incondicional. Um
servidor anterior a esses campos os ignora e também grava sem condição.

## Documentação embutida para agentes

O catálogo de documentação está em `GET /api/v1/docs?q=token`. Cada entrada tem um
`id`, título, descrição, categoria e caminho de `source` do repositório.
`GET /api/v1/docs/{id}` retorna esses metadados mais `markdown`, a
`version` do pacote do binário, uma `release` selecionada e as `releases` disponíveis. Estes são
guias de produto somente leitura, independentes de escopos de projeto e do conteúdo do banco de dados.
Eles usam a mesma autenticação que as outras rotas da API. A busca é limitada a
200 caracteres, e ids de documento e releases desconhecidos retornam 404.

O navegador usa `/web/docs` e `/web/docs/{id}`. Um sufixo `.md` retorna
`text/markdown` em vez de HTML. O changelog tem como padrão Unreleased, e
séries arquivadas têm como padrão sua primeira release. Use `?release=3.2.2` para uma
release ou `?release=all` para uma série inteira. Os guias e arquivos de changelog são
compilados no binário, incluindo imagens Docker construídas a partir do código-fonte, de modo que nenhuma conexão com
a internet ou LLM em execução é necessária. Links do repositório fora do catálogo
curado abrem no GitHub. Essas páginas descrevem capacidades entregues e não
expõem a configuração ou credenciais do servidor em execução. Aplique seu caminho
base e web slug configurados a estes exemplos.
