output "addresses" {
  description = "Public address of each app."
  value       = { for k, app in azurerm_container_app.engine : k => "https://${app.ingress[0].fqdn}" }
}
