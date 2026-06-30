# OWL Ontology

The SWKAF OWL vocabulary defines all classes and properties used across
short-term and long-term memory.  Two namespaces are used:

| Prefix | Namespace |
|--------|-----------|
| `agent` | `https://swkaf.dev/ontology/agent#` |
| `mem` | `https://swkaf.dev/ontology/memory#` |

## Classes

### Agent domain (`agent:`)

| Class | Purpose |
|-------|---------|
| `Agent` | An SWKAF agent instance |
| `Thread` | A conversation session |
| `Turn` | A single message turn |
| `ToolCall` | A tool invocation record |
| `Message` | A generic message |

### Memory domain (`mem:`)

| Class | Purpose |
|-------|---------|
| `LongTermMemory` | Top-level class for persistent memory |
| `ShortTermMemory` | Top-level class for per-thread memory |
| `Fact` | A structured (subject, predicate, object) fact |
| `Preference` | A key/value user or app setting |
| `Entity` | A named entity that facts can refer to |

Subclass relationships:
- `Fact` ⊑ `ShortTermMemory`
- `Preference` ⊑ `LongTermMemory`
- `Entity` ⊑ `LongTermMemory`

## Properties

### Object properties

| Property | Domain | Range | Purpose |
|----------|--------|-------|---------|
| `agent:hasThread` | Agent | Thread | Links agent to its threads |
| `agent:hasTurn` | Thread | Turn | Orders turns within a thread |
| `agent:hasToolCall` | Turn | ToolCall | Associates a turn with its tool calls |
| `agent:nextTurn` | Turn | Turn | Links consecutive turns |
| `mem:refersToEntity` | Fact | Entity | Links a fact to the entity it describes |

### Datatype properties — agent domain

| Property | Type | Purpose |
|----------|------|---------|
| `agent:agentId` | string | Unique agent identifier |
| `agent:threadId` | string | Thread identifier |
| `agent:turnIndex` | integer | Turn sequence number |
| `agent:role` | string | `"user"`, `"assistant"`, or `"tool"` |
| `agent:content` | string | Message content |
| `agent:toolName` | string | Name of the called tool |
| `agent:toolArgs` | string | JSON-serialised arguments |
| `agent:toolResult` | string | Tool execution result |
| `agent:timestamp` | dateTime | Message timestamp |

### Datatype properties — memory domain

| Property | Type | Purpose |
|----------|------|---------|
| `mem:key` | string | Preference key |
| `mem:namespace` | string | Preference namespace for scoping |
| `mem:value` | string | JSON-serialised preference value |
| `mem:summary` | string | Human-readable fact summary |
| `mem:subject` | string | Fact subject |
| `mem:predicate` | string | Fact predicate |
| `mem:object` | string | Fact object |
| `mem:confidence` | float | Fact confidence (0.0–1.0) |
| `mem:created` | dateTime | Creation timestamp |
| `mem:updated` | dateTime | Last update timestamp |
| `mem:fromThread` | string | Back-link to originating thread |

### Functional properties

The following properties are declared as `owl:FunctionalProperty` (single-valued):

- `agent:agentId`, `agent:threadId`, `agent:turnIndex`, `agent:role`
- `mem:key`, `mem:namespace`, `mem:confidence`, `mem:subject`, `mem:predicate`

This enables the OWL-RL reasoner to enforce that each individual has at most
one value for these properties.

## Bootstrap

The ontology is loaded into every memory graph at construction time via
`bootstrap_triples()`.  This ensures all class and property URIs are declared
before any data is stored, which is required for OWL-RL reasoning to work
correctly.
