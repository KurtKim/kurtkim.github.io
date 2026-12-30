---
title: "{{ replace .Name "-" " " | title }}"
date: {{ .Date }}
draft: true
{{- if eq .Type "post" }}
params:
    categories: [Projects] # Research 또는 Projects
    # series: ["LLM From Scratch"]
    # series_weight: 1
    tags: []
{{- end }}
---

