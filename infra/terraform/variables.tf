variable "subscription_id" {
  description = "Azure subscription that pays for the demo."
  type        = string
}

variable "alert_email" {
  description = "Receives a message when spending passes half of the budget, or will pass all of it."
  type        = string
}

variable "budget_start" {
  description = "First day of the current month, for example 2027-01-01T00:00:00Z."
  type        = string
}

variable "monthly_budget" {
  description = "Spending alert in the currency of the subscription. It warns, it does not stop."
  type        = number
  default     = 10
}

variable "name" {
  description = "Prefix of every resource."
  type        = string
  default     = "discount-engine"
}

variable "location" {
  type    = string
  default = "germanywestcentral"
}

variable "image" {
  type    = string
  default = "ghcr.io/dhakshithamohanrao/discount-decision-engine:latest"
}
