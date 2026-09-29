"""Password reset email template."""

from typing import Tuple


def render_password_reset_email(user_email: str, reset_link: str) -> Tuple[str, str, str]:
    """Render subject, HTML, and plaintext for password reset requests.

    Returns:
        tuple of (subject, html_content, text_content)
    """
    subject = "Reset your password - Adaptive Vision Defect Detection"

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
      background-color: #dc2626;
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
    <p>We received a request to reset the password for your account associated with <strong>{user_email}</strong>.</p>
    <div class="button-container">
      <a href="{reset_link}" class="button" target="_blank">Reset Password</a>
    </div>
    <p>This password reset link will expire in 1 hour. If you did not request a password reset, you can safely ignore this email; your password will remain unchanged.</p>
    <div class="footer">
      <p>If the button above does not work, copy and paste this URL into your browser:</p>
      <p><a href="{reset_link}" style="color: #dc2626;">{reset_link}</a></p>
    </div>
  </div>
</body>
</html>"""

    text = f"""Adaptive Vision Defect Detection

Hello,

We received a request to reset the password for your account ({user_email}).

To reset your password, visit the link below:
{reset_link}

This password reset link will expire in 1 hour. If you did not request a password reset, you can safely ignore this email; your password will remain unchanged.
"""

    return subject, html, text
