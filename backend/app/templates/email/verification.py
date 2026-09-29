"""Verification email template for new account activation."""

from typing import Tuple


def render_verification_email(user_email: str, verification_link: str) -> Tuple[str, str, str]:
    """Render subject, HTML, and plaintext for email address verification.

    Returns:
        tuple of (subject, html_content, text_content)
    """
    subject = "Verify your email - Adaptive Vision Defect Detection"

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>{subject}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
      background-color: #f4f6f8;
      margin: 0;
      padding: 30px 15px;
      color: #1f2937;
    }}
    .container {{
      max-width: 560px;
      margin: 0 auto;
      background: #ffffff;
      border-radius: 8px;
      padding: 36px;
      box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
      border: 1px solid #e5e7eb;
    }}
    h1 {{
      font-size: 20px;
      font-weight: 600;
      color: #111827;
      margin-top: 0;
      margin-bottom: 16px;
    }}
    p {{
      font-size: 15px;
      line-height: 1.5;
      color: #4b5563;
      margin-bottom: 20px;
    }}
    .button-container {{
      text-align: center;
      margin: 28px 0;
    }}
    .button {{
      display: inline-block;
      background-color: #2563eb;
      color: #ffffff !important;
      font-weight: 500;
      font-size: 15px;
      text-decoration: none;
      padding: 12px 24px;
      border-radius: 6px;
    }}
    .footer {{
      margin-top: 32px;
      padding-top: 20px;
      border-top: 1px solid #e5e7eb;
      font-size: 13px;
      color: #9ca3af;
      word-break: break-all;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Adaptive Vision Defect Detection</h1>
    <p>Hello,</p>
    <p>Thank you for signing up. Please verify your email address (<strong>{user_email}</strong>) to activate your account and start inspecting manufacturing images.</p>
    <div class="button-container">
      <a href="{verification_link}" class="button" target="_blank">Verify Email Address</a>
    </div>
    <p>This verification link will expire in 24 hours. If you did not create this account, no further action is required.</p>
    <div class="footer">
      <p>If the button above does not work, copy and paste this URL into your browser:</p>
      <p><a href="{verification_link}" style="color: #2563eb;">{verification_link}</a></p>
    </div>
  </div>
</body>
</html>"""

    text = f"""Adaptive Vision Defect Detection

Hello,

Thank you for signing up. Please verify your email address ({user_email}) to activate your account:

{verification_link}

This verification link will expire in 24 hours. If you did not create this account, no further action is required.
"""

    return subject, html, text
