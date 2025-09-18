# 문서 수 확인
# curl -s 'http://localhost:9200/ilhaeng-embeddings/_count' | jq

import json, glob, numpy as np, requests

vec = np.load(sorted(glob.glob('../clovaEmbedding/embedding/output/*.npy'))[0]).tolist()
print(vec)
query = {
    "size": 5,
    "query":
        {"knn":
             {"jobReasoning":
                  {"vector": vec, "k": 5}
              }
         }
}

response = requests.post('http://localhost:9200/ilhaeng-embeddings/_search',
                  headers={'Content-Type':'application/json'},
                  data=json.dumps(query))

print(response.status_code, response.text[:500])
