# Zils Primitives + Agent Memory Plugins

Use Zils Primitives (`commit`, `supersession`, and `keep(..., mode="independent_noul")`) as a calibrated control plane in front of **Mem0**, **LangGraph / LangMem**, or **Zep / Graphiti**:

- **Write gate (`commit`):** skip routine chatter and status checks before touching your vector/graph store.
- **Lifecycle reconciliation (`supersession`):** distinguish permanent replacements (`replace`), temporary/conditional overrides (`override`, keeping the original standing rule!), withdrawals (`withdraw`), and duplicates.
- **Honest retrieval filtering (`keep`, `independent_noul`):** return only truly applicable memories — including an honest empty list `[]` when nothing applies.

## 1. Mem0 (Python)

```python
from mem0 import Memory
from zils_sdk import ZilsClient
from zils_sdk.memory import ZilsMem0Memory

client = ZilsClient()
mem = ZilsMem0Memory(client, Memory(), user_id="user_42")

# Skips chatter; replaces/withdraws stale rules; preserves originals on scoped overrides
outcome = mem.add("Just for this Austin trip, book me an aisle seat instead.")
print(outcome["plan"].action, outcome["plan"].scope, outcome["plan"].keep_original)

# Filters retrieved candidates independently (empty list if none apply)
relevant, _ = mem.search("Booking flight to Austin next week")
```

## 2. LangGraph / LangMem `BaseStore` (Python)

```python
from langgraph.store.memory import InMemoryStore
from zils_sdk import ZilsClient
from zils_sdk.memory import ZilsLangMemStore

client = ZilsClient()
store = ZilsLangMemStore(client, InMemoryStore(), namespace=("users", "u1", "memories"))

store.remember("Cap domestic flights at $600.")
store.remember("Actually raise my domestic flight cap to $750 going forward.")
relevant, _ = store.recall("Book a flight from SFO to NYC")
```

## 3. Zep / Graphiti Temporal Edge Guard (Python)

```python
from zils_sdk import ZilsClient
from zils_sdk.memory import MemoryRecord, ZilsGraphitiGuard

guard = ZilsGraphitiGuard(ZilsClient())
active = [MemoryRecord(id="edge_1", text="User prefers window seats on flights.")]

plan = guard.evaluate_episode(
    "Just for my Austin trip, book an aisle seat.",
    active_facts=active,
)
# plan["invalidate_edge_ids"] == []  (standing preference preserved!)
# plan["preserve_edge_ids"] == ["edge_1"]
# plan["scope"] == "temporary"
```

## 4. Mem0 (TypeScript)

```ts
import { ZilsClient, createZilsMem0Adapter } from '@zils/sdk';

const adapter = createZilsMem0Adapter(new ZilsClient(), mem0Client, { userId: 'user_42' });
const { plan, deleted } = await adapter.add('Cancel my old window-seat default.');
const { selected } = await adapter.search('Booking a flight');
```
