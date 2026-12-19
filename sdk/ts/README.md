# @telltale/sdk (TypeScript)

Typed client for the TELLTALE server plus helpers for the after-conversation review screen.

```ts
import { TelltaleClient, summarize, formatReport } from "@telltale/sdk";

const client = new TelltaleClient({ baseUrl: "http://localhost:8080" });
const session = await client.createSession({
  device: "phone_bridge", subject_alias: "p017", consent_method: "in_app", context: "research",
});
session.onReport((r) => console.log(formatReport(r)));
await session.connect();

// later
const summary = summarize(session.reports); // episodes, mean score, which modality drove the score
```

Sessions for blocked contexts (employment, education, law enforcement, border control) throw `ConsentRefusedError`.

```bash
npm install && npm test
```
