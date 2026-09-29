import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# If executed directly as a script, prevent shadowing of Python's standard library 'email'
current_file_dir = str(Path(__file__).resolve().parent)
if sys.path and sys.path[0] == current_file_dir:
    sys.path.pop(0)

root_dir = str(Path(__file__).resolve().parent.parent.parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import resend

from backend.app.core.config import settings

logger = logging.getLogger("adaptive_vision.email")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(levelname)s] [%(name)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def send_email(
    to: Union[str, List[str]],
    subject: str,
    html: str,
    text: str,
    from_address: Optional[str] = None,
) -> bool:
    """Send an email using Resend transactional API.

    This function never raises an exception; failures are logged with full Resend
    error details and return False so calling endpoints do not crash.

    Args:
        to: Recipient email address or list of addresses.
        subject: Email subject line.
        html: Rendered HTML body.
        text: Plaintext fallback body.
        from_address: Optional sender override; defaults to settings.RESEND_FROM_ADDRESS.

    Returns:
        bool: True if Resend accepted the email, False otherwise.
    """
    api_key = settings.RESEND_API_KEY or os.getenv("RESEND_API_KEY")
    if not api_key:
        logger.warning(
            "Cannot send email: RESEND_API_KEY is not configured in environment or settings."
        )
        return False

    resend.api_key = api_key
    sender = from_address or settings.RESEND_FROM_ADDRESS
    recipient_list = [to] if isinstance(to, str) else list(to)

    params: Dict[str, Any] = {
        "from": sender,
        "to": recipient_list,
        "subject": subject,
        "html": html,
        "text": text,
    }

    try:
        response = resend.Emails.send(params)
        email_id = None
        if isinstance(response, dict):
            email_id = response.get("id")
        elif hasattr(response, "id"):
            email_id = response.id

        logger.info(
            f"Email successfully dispatched to {recipient_list} via Resend. Email ID: {email_id}"
        )
        return True

    except Exception as exc:
        error_details = str(exc)
        logger.error(
            f"Failed to send email to {recipient_list} from '{sender}'. "
            f"Resend error: {type(exc).__name__}: {error_details}"
        )
        return False


def verify_or_register_domain(domain_name: str = "gokulp.online") -> Dict[str, Any]:
    """Check if domain is registered in Resend account; register if missing.

    Prints current status and required DNS records in a clean table.
    """
    api_key = settings.RESEND_API_KEY or os.getenv("RESEND_API_KEY")
    if not api_key:
        raise ValueError("RESEND_API_KEY is missing. Please configure it in .env first.")

    resend.api_key = api_key
    domain_clean = domain_name.strip().lower()

    print("\n" + "=" * 75)
    print(f">>> RESEND DOMAIN VERIFICATION & REGISTRATION: {domain_clean} <<<")
    print("=" * 75)

    # 1. Check existing domains
    domains_resp = resend.Domains.list()
    domain_list = domains_resp.get("data", []) if isinstance(domains_resp, dict) else getattr(domains_resp, "data", [])

    matched = None
    for d in domain_list:
        name = d.get("name") if isinstance(d, dict) else getattr(d, "name", "")
        if name.lower() == domain_clean:
            matched = d
            break

    domain_id = None
    if matched:
        domain_id = matched.get("id") if isinstance(matched, dict) else getattr(matched, "id", None)
        print(f"Status: Found existing domain record for '{domain_clean}' (ID: {domain_id})")
    else:
        print(f"Status: Domain '{domain_clean}' not found in account. Registering new domain...")
        create_resp = resend.Domains.create({"name": domain_clean})
        domain_id = create_resp.get("id") if isinstance(create_resp, dict) else getattr(create_resp, "id", None)
        print(f"Status: Registered '{domain_clean}' (ID: {domain_id})")

    # 2. Fetch full domain status with DNS records
    domain_info = resend.Domains.get(domain_id)
    status = domain_info.get("status") if isinstance(domain_info, dict) else getattr(domain_info, "status", "unknown")
    region = domain_info.get("region") if isinstance(domain_info, dict) else getattr(domain_info, "region", "unknown")
    records = domain_info.get("records", []) if isinstance(domain_info, dict) else getattr(domain_info, "records", [])

    print(f"Verification Status: {status.upper()}")
    print(f"Mail Region:         {region}")
    print("-" * 75)

    if status.lower() == "verified":
        print("SUCCESS: Domain is verified and ready for production sending.")
    else:
        print("ACTION REQUIRED: Add the following DNS records at your DNS provider:")

    print("\n{:<8} {:<24} {:<8} {:<10} {}".format("TYPE", "NAME", "PRIORITY", "STATUS", "VALUE"))
    print("-" * 75)
    for rec in records:
        rtype = rec.get("type", "")
        rname = rec.get("name", "")
        rval = rec.get("value", "")
        rstatus = rec.get("status", "pending")
        rpriority = str(rec.get("priority", "-"))
        # Truncate value if very long for terminal display
        display_val = rval if len(rval) <= 50 else f"{rval[:47]}..."
        print(f"{rtype:<8} {rname:<24} {rpriority:<8} {rstatus:<10} {display_val}")

    print("=" * 75 + "\n")
    return domain_info


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    target_domain = sys.argv[1] if len(sys.argv) > 1 else "gokulp.online"
    verify_or_register_domain(target_domain)
