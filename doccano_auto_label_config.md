# Doccano Auto-Labeling Config (Custom REST Request)

Use this template to connect your NER API to Doccano for sequence labeling.

**Note:** Doccano requires ALL five fields: `url`, `method`, `params`, `headers`, `body`. You must provide values for each before saving.

- **"No data available"** when adding params/headers/body → Upgrade: `pip install auto-labeling-pipeline==0.1.21` (in Doccano's env).
- **"attributes does not match"** → Ensure url, method, params, headers, and body are all filled. Use empty `{}` for params if you have none.

## 1. Start the API

```powershell
cd "a:\Scanscribe_Projects\NLP"
.\.venv\Scripts\pip.exe install flask
.\.venv\Scripts\python.exe api.py --model models/incident_ner --port 5000
```

For remote Doccano (e.g. Docker), use `--host 0.0.0.0` so the API is reachable.

## 2. Doccano Settings

**Add CONTEXT label:** Project Settings → Labels → add `CONTEXT` (for situational/narrative phrases).

**Settings → Auto Labeling → Create → Custom REST Request**

Fill all five required fields:

### url
```
http://localhost:5000/
```
*(Use `http://YOUR_SERVER_IP:5000/` if Doccano runs elsewhere (e.g. Docker).)*

### method
```
POST
```

### params
Must be present. Click **Add** and add one key-value (e.g. key: `dummy`, value: `1`) if you have no query params. Some Doccano versions require at least one entry.

### headers
Click **Add** and add:
| Key           | Value              |
|---------------|--------------------|
| Content-Type  | application/json   |

### body
Click **Add** and add:
| Key  | Value       |
|------|-------------|
| text | `{{ text }}` |

*(`{{ text }}` is a Doccano placeholder replaced with the document text.)*

## 3. Response mapping (Jinja2)

Doccano expects sequence-labeling format. The API returns:

```json
[
  { "label": "LOC", "start_offset": 0, "end_offset": 10 },
  { "label": "EVT_TYPE", "start_offset": 15, "end_offset": 27 }
]
```

**Mapping template** (use as-is if API returns this format):

```jinja2
{{ input }}
```

If the API returns `{ "entities": [...] }` instead:

```jinja2
{{ input.entities }}
```

## 4. Label mapping

Map API labels to your Doccano labels:

| From (API) | To (Doccano) |
|------------|--------------|
| LOC        | LOC          |
| DESC       | DESC         |
| EVT_TYPE   | EVT_TYPE     |
| UNIT       | UNIT         |
| ADDRESS    | ADDRESS      |
| X_STREET   | X_STREET     |
| SUBJECT    | SUBJECT      |
| VEHICLE    | VEHICLE      |
| STATUS     | STATUS       |
| AGENCY     | AGENCY       |
| CONTEXT    | CONTEXT      |

Add a row for each entity type in your project.

**CONTEXT** = situational/narrative info (e.g. "They'll be in the parking lot", "silver cobalt following them since E Highway").

## 5. Test

1. Use sample text in Doccano’s test panel.
2. Confirm the API returns entities in the expected format.
3. Enable Auto Labeling on the annotation page.

## API response format

The API returns a JSON array of entities:

```json
[
  { "label": "UNIT", "start_offset": 0, "end_offset": 3 },
  { "label": "EVT_TYPE", "start_offset": 44, "end_offset": 56 },
  { "label": "LOC", "start_offset": 100, "end_offset": 127 }
]
```

- `label`: Entity type (LOC, DESC, EVT_TYPE, UNIT, CONTEXT, etc.)
- `start_offset`: Start character index (0-based)
- `end_offset`: End character index (exclusive)
