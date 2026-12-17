# Security policy

The main branch receives fixes. Use this demonstration locally with synthetic documents. Never point it at a production support database.

## Report privately

Use [GitHub private vulnerability reporting](https://github.com/abhish12345/rag-tenant-isolation-demo/security/advisories/new) if available. Otherwise contact the maintainer through the private contact options on [the maintainer profile](https://github.com/abhish12345). If unavailable, request a private channel in an issue without disclosing details.

Include the commit, impact and a minimal synthetic reproduction. Omit secrets, personal information and real documents.

## Key handling

Treat all keys from earlier versions and tests as public. Generate fresh keys per installation. To revoke a key, replace its value in TENANT_API_KEYS and restart the service. If credentials leak, rotate them immediately. Keep the Chroma directory and model endpoint private.
