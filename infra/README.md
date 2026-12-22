# Running the engine on Azure

The deployment workflow stays off until you finish these steps. Azure bills the subscription you choose. Both apps scale to zero when nobody uses them, and the spending alert is created before anything else.

1. Install [Terraform](https://developer.hashicorp.com/terraform/install) and the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli), then run `az login`.
2. Create `infra/terraform/terraform.tfvars` (ignored by git) with `subscription_id`, `alert_email` and `budget_start`.
3. Publish the first image: run `docker build -f infra/Dockerfile .` and push it to the address in `variables.tf`. Make the package public on GitHub, so that Azure can read it without a password.
4. In `infra/terraform`, run `terraform init` and `terraform apply`. The output shows both addresses.
5. Let GitHub sign in without a stored password: create an app registration with a federated credential for the environment `production` of this repository, and give it the Contributor role on the resource group only.
6. Add the repository variables `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP` and `AZURE_DEPLOY=true`.

From then on, every green build on main is released: the new version starts without visitors, `check_health.py` calls it, and only a healthy version receives the visitors. A failed one is switched off and the old version keeps running.

**Limits.** Plans are stored inside the container and disappear when it restarts. That is fine for a demo and not for a real shop, which needs a database. The API has no login, so use it with simulated customers only.
