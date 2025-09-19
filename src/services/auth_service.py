"""
Enterprise Authentication Service with JWT and RBAC.

This service provides comprehensive authentication and authorization features
including JWT token management, role-based access control, user management,
and security policies for the research assistant API.
"""

import asyncio
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Any, Tuple
from enum import Enum
from dataclasses import dataclass
import json

import jwt
from passlib.context import CryptContext
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_, or_, desc, func
from sqlalchemy.orm import selectinload

from src.core.config import settings
from src.core.logging import LoggingMixin
from src.models.auth import User, Role, Permission, UserRole, UserSession, SecurityPolicy
from src.models.database import get_async_session


class TokenType(Enum):
    """Types of authentication tokens."""
    ACCESS = "access"
    REFRESH = "refresh"
    API_KEY = "api_key"
    RESET_PASSWORD = "reset_password"
    EMAIL_VERIFICATION = "email_verification"


class PermissionLevel(Enum):
    """Permission levels for fine-grained access control."""
    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    ADMIN = "admin"


@dataclass
class TokenPayload:
    """JWT token payload structure."""
    user_id: str
    username: str
    roles: List[str]
    permissions: List[str]
    token_type: TokenType
    session_id: Optional[str] = None
    expires_at: Optional[datetime] = None


@dataclass
class AuthContext:
    """Authentication context for requests."""
    user: User
    roles: List[Role]
    permissions: Set[str]
    session_id: Optional[str]
    token_payload: TokenPayload


class AuthenticationService(LoggingMixin):
    """
    Enterprise authentication service with comprehensive security features.

    Provides JWT token management, role-based access control, session management,
    and advanced security policies for the research assistant.
    """

    def __init__(self):
        """Initialize authentication service."""
        self.pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
        self.secret_key = settings.SECRET_KEY
        self.algorithm = settings.ALGORITHM
        self.access_token_expire = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
        self.refresh_token_expire = timedelta(days=7)

        # Security policies
        self.max_login_attempts = 5
        self.lockout_duration = timedelta(minutes=30)
        self.password_min_length = 8
        self.require_password_complexity = True

        # Session management
        self.max_sessions_per_user = 10
        self.session_timeout = timedelta(hours=24)

    # =================
    # USER MANAGEMENT
    # =================

    async def create_user(
        self,
        db: AsyncSession,
        username: str,
        email: str,
        password: str,
        full_name: Optional[str] = None,
        is_active: bool = True,
        roles: Optional[List[str]] = None
    ) -> User:
        """
        Create a new user with optional roles.

        Args:
            db: Database session
            username: Unique username
            email: User email address
            password: Plain text password
            full_name: Optional full name
            is_active: Whether user is active
            roles: List of role names to assign

        Returns:
            Created user object

        Raises:
            ValueError: If user creation fails validation
        """
        self.logger.info(f"Creating user: {username}")

        # Validate password
        self._validate_password(password)

        # Check if user exists
        await self._check_user_uniqueness(db, username, email)

        # Hash password
        hashed_password = self.hash_password(password)

        # Create user
        user = User(
            username=username,
            email=email,
            full_name=full_name,
            hashed_password=hashed_password,
            is_active=is_active,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow()
        )

        db.add(user)
        await db.flush()  # Get user ID

        # Assign roles if provided
        if roles:
            await self._assign_roles_to_user(db, user.id, roles)

        await db.commit()

        self.logger.info(f"User created successfully: {user.id}")
        return user

    async def authenticate_user(
        self,
        db: AsyncSession,
        username: str,
        password: str,
        user_agent: Optional[str] = None,
        ip_address: Optional[str] = None
    ) -> Tuple[Optional[User], Optional[str]]:
        """
        Authenticate user and create session.

        Args:
            db: Database session
            username: Username or email
            password: Plain text password
            user_agent: Client user agent
            ip_address: Client IP address

        Returns:
            Tuple of (User object, session_id) if successful, (None, None) otherwise
        """
        self.logger.info(f"Authenticating user: {username}")

        # Get user
        user = await self.get_user_by_username(db, username)
        if not user:
            await self._log_failed_login(db, username, ip_address, "User not found")
            return None, None

        # Check if account is locked
        if await self._is_account_locked(db, user.id):
            await self._log_failed_login(db, username, ip_address, "Account locked")
            return None, None

        # Verify password
        if not self.verify_password(password, user.hashed_password):
            await self._increment_failed_login_attempts(db, user.id, ip_address)
            await self._log_failed_login(db, username, ip_address, "Invalid password")
            return None, None

        # Check if user is active
        if not user.is_active:
            await self._log_failed_login(db, username, ip_address, "User inactive")
            return None, None

        # Create session
        session_id = await self._create_user_session(
            db, user.id, user_agent, ip_address
        )

        # Reset failed login attempts
        await self._reset_failed_login_attempts(db, user.id)

        self.logger.info(f"User authenticated successfully: {user.id}")
        return user, session_id

    async def get_user_by_username(
        self,
        db: AsyncSession,
        username: str
    ) -> Optional[User]:
        """Get user by username or email."""
        result = await db.execute(
            select(User)
            .options(selectinload(User.user_roles).selectinload(UserRole.role))
            .where(
                or_(
                    User.username == username,
                    User.email == username
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_user_permissions(
        self,
        db: AsyncSession,
        user_id: str
    ) -> Set[str]:
        """Get all permissions for a user."""
        # Get user with roles and permissions
        result = await db.execute(
            select(User)
            .options(
                selectinload(User.user_roles)
                .selectinload(UserRole.role)
                .selectinload(Role.permissions)
            )
            .where(User.id == user_id)
        )
        user = result.scalar_one_or_none()

        if not user:
            return set()

        permissions = set()
        for user_role in user.user_roles:
            if user_role.role:
                for permission in user_role.role.permissions:
                    permissions.add(permission.name)

        return permissions

    # =================
    # TOKEN MANAGEMENT
    # =================

    def create_access_token(
        self,
        user: User,
        roles: List[str],
        permissions: List[str],
        session_id: Optional[str] = None
    ) -> str:
        """Create JWT access token."""
        expires_at = datetime.utcnow() + self.access_token_expire

        payload = {
            "user_id": str(user.id),
            "username": user.username,
            "roles": roles,
            "permissions": permissions,
            "token_type": TokenType.ACCESS.value,
            "session_id": session_id,
            "exp": expires_at,
            "iat": datetime.utcnow(),
            "sub": str(user.id)
        }

        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

    def create_refresh_token(
        self,
        user: User,
        session_id: str
    ) -> str:
        """Create JWT refresh token."""
        expires_at = datetime.utcnow() + self.refresh_token_expire

        payload = {
            "user_id": str(user.id),
            "username": user.username,
            "token_type": TokenType.REFRESH.value,
            "session_id": session_id,
            "exp": expires_at,
            "iat": datetime.utcnow(),
            "sub": str(user.id)
        }

        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

    async def verify_token(
        self,
        db: AsyncSession,
        token: str,
        expected_type: TokenType = TokenType.ACCESS
    ) -> Optional[TokenPayload]:
        """Verify and decode JWT token."""
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=[self.algorithm])

            # Verify token type
            if payload.get("token_type") != expected_type.value:
                return None

            # Check if session is valid (for access tokens)
            if expected_type == TokenType.ACCESS and "session_id" in payload:
                session_valid = await self._is_session_valid(db, payload["session_id"])
                if not session_valid:
                    return None

            return TokenPayload(
                user_id=payload["user_id"],
                username=payload["username"],
                roles=payload.get("roles", []),
                permissions=payload.get("permissions", []),
                token_type=TokenType(payload["token_type"]),
                session_id=payload.get("session_id"),
                expires_at=datetime.fromtimestamp(payload["exp"])
            )

        except jwt.ExpiredSignatureError:
            self.logger.warning("Token has expired")
            return None
        except jwt.InvalidTokenError as e:
            self.logger.warning(f"Invalid token: {e}")
            return None

    async def refresh_access_token(
        self,
        db: AsyncSession,
        refresh_token: str
    ) -> Optional[Tuple[str, str]]:
        """Refresh access token using refresh token."""
        # Verify refresh token
        token_payload = await self.verify_token(db, refresh_token, TokenType.REFRESH)
        if not token_payload:
            return None

        # Get user with current roles and permissions
        user = await self.get_user_by_username(db, token_payload.username)
        if not user or not user.is_active:
            return None

        # Get current roles and permissions
        roles = [ur.role.name for ur in user.user_roles if ur.role]
        permissions = list(await self.get_user_permissions(db, user.id))

        # Create new tokens
        new_access_token = self.create_access_token(
            user, roles, permissions, token_payload.session_id
        )
        new_refresh_token = self.create_refresh_token(user, token_payload.session_id)

        return new_access_token, new_refresh_token

    # =================
    # ROLE-BASED ACCESS CONTROL
    # =================

    async def create_role(
        self,
        db: AsyncSession,
        name: str,
        description: Optional[str] = None,
        permissions: Optional[List[str]] = None
    ) -> Role:
        """Create a new role with permissions."""
        self.logger.info(f"Creating role: {name}")

        role = Role(
            name=name,
            description=description,
            created_at=datetime.utcnow()
        )

        db.add(role)
        await db.flush()

        # Assign permissions
        if permissions:
            await self._assign_permissions_to_role(db, role.id, permissions)

        await db.commit()
        return role

    async def assign_role_to_user(
        self,
        db: AsyncSession,
        user_id: str,
        role_name: str
    ) -> bool:
        """Assign role to user."""
        try:
            # Get role
            role_result = await db.execute(
                select(Role).where(Role.name == role_name)
            )
            role = role_result.scalar_one_or_none()
            if not role:
                return False

            # Check if already assigned
            existing_result = await db.execute(
                select(UserRole).where(
                    and_(
                        UserRole.user_id == user_id,
                        UserRole.role_id == role.id
                    )
                )
            )
            if existing_result.scalar_one_or_none():
                return True  # Already assigned

            # Create assignment
            user_role = UserRole(
                user_id=user_id,
                role_id=role.id,
                assigned_at=datetime.utcnow()
            )

            db.add(user_role)
            await db.commit()

            self.logger.info(f"Role {role_name} assigned to user {user_id}")
            return True

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to assign role: {e}")
            return False

    async def check_permission(
        self,
        auth_context: AuthContext,
        permission: str,
        resource_id: Optional[str] = None
    ) -> bool:
        """Check if user has specific permission."""
        # Check direct permission
        if permission in auth_context.permissions:
            return True

        # Check admin permission (admin can do everything)
        if "admin" in auth_context.permissions:
            return True

        # Resource-specific permission checks could be added here
        return False

    async def require_permission(
        self,
        auth_context: AuthContext,
        permission: str,
        resource_id: Optional[str] = None
    ) -> None:
        """Require specific permission, raise exception if not authorized."""
        if not await self.check_permission(auth_context, permission, resource_id):
            raise PermissionError(f"Permission denied: {permission}")

    # =================
    # SESSION MANAGEMENT
    # =================

    async def logout_user(
        self,
        db: AsyncSession,
        session_id: str
    ) -> bool:
        """Logout user by invalidating session."""
        try:
            result = await db.execute(
                select(UserSession).where(UserSession.id == session_id)
            )
            session = result.scalar_one_or_none()

            if session:
                session.is_active = False
                session.ended_at = datetime.utcnow()
                await db.commit()

            return True

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to logout user: {e}")
            return False

    async def logout_all_sessions(
        self,
        db: AsyncSession,
        user_id: str
    ) -> int:
        """Logout user from all sessions."""
        try:
            result = await db.execute(
                select(UserSession).where(
                    and_(
                        UserSession.user_id == user_id,
                        UserSession.is_active == True
                    )
                )
            )
            sessions = result.scalars().all()

            count = 0
            for session in sessions:
                session.is_active = False
                session.ended_at = datetime.utcnow()
                count += 1

            await db.commit()
            return count

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to logout all sessions: {e}")
            return 0

    async def get_active_sessions(
        self,
        db: AsyncSession,
        user_id: str
    ) -> List[UserSession]:
        """Get all active sessions for a user."""
        result = await db.execute(
            select(UserSession)
            .where(
                and_(
                    UserSession.user_id == user_id,
                    UserSession.is_active == True
                )
            )
            .order_by(desc(UserSession.created_at))
        )
        return result.scalars().all()

    # =================
    # SECURITY FEATURES
    # =================

    def hash_password(self, password: str) -> str:
        """Hash password using bcrypt."""
        return self.pwd_context.hash(password)

    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        """Verify password against hash."""
        return self.pwd_context.verify(plain_password, hashed_password)

    def generate_api_key(self) -> str:
        """Generate secure API key."""
        return secrets.token_urlsafe(32)

    async def change_password(
        self,
        db: AsyncSession,
        user_id: str,
        current_password: str,
        new_password: str
    ) -> bool:
        """Change user password."""
        try:
            # Get user
            result = await db.execute(
                select(User).where(User.id == user_id)
            )
            user = result.scalar_one_or_none()
            if not user:
                return False

            # Verify current password
            if not self.verify_password(current_password, user.hashed_password):
                return False

            # Validate new password
            self._validate_password(new_password)

            # Update password
            user.hashed_password = self.hash_password(new_password)
            user.updated_at = datetime.utcnow()

            await db.commit()

            # Logout all sessions to force re-authentication
            await self.logout_all_sessions(db, user_id)

            self.logger.info(f"Password changed for user {user_id}")
            return True

        except Exception as e:
            await db.rollback()
            self.logger.error(f"Failed to change password: {e}")
            return False

    # =================
    # PRIVATE HELPER METHODS
    # =================

    def _validate_password(self, password: str) -> None:
        """Validate password complexity."""
        if len(password) < self.password_min_length:
            raise ValueError(f"Password must be at least {self.password_min_length} characters")

        if self.require_password_complexity:
            if not any(c.isupper() for c in password):
                raise ValueError("Password must contain at least one uppercase letter")
            if not any(c.islower() for c in password):
                raise ValueError("Password must contain at least one lowercase letter")
            if not any(c.isdigit() for c in password):
                raise ValueError("Password must contain at least one digit")

    async def _check_user_uniqueness(
        self,
        db: AsyncSession,
        username: str,
        email: str
    ) -> None:
        """Check if username and email are unique."""
        # Check username
        result = await db.execute(
            select(User).where(User.username == username)
        )
        if result.scalar_one_or_none():
            raise ValueError("Username already exists")

        # Check email
        result = await db.execute(
            select(User).where(User.email == email)
        )
        if result.scalar_one_or_none():
            raise ValueError("Email already exists")

    async def _assign_roles_to_user(
        self,
        db: AsyncSession,
        user_id: str,
        role_names: List[str]
    ) -> None:
        """Assign multiple roles to user."""
        for role_name in role_names:
            await self.assign_role_to_user(db, user_id, role_name)

    async def _assign_permissions_to_role(
        self,
        db: AsyncSession,
        role_id: str,
        permission_names: List[str]
    ) -> None:
        """Assign permissions to role."""
        for permission_name in permission_names:
            # Create permission if it doesn't exist
            perm_result = await db.execute(
                select(Permission).where(Permission.name == permission_name)
            )
            permission = perm_result.scalar_one_or_none()

            if not permission:
                permission = Permission(
                    name=permission_name,
                    description=f"Auto-created permission: {permission_name}"
                )
                db.add(permission)
                await db.flush()

            # Associate with role (would need RolePermission table)
            # This is simplified - actual implementation would need proper many-to-many

    async def _create_user_session(
        self,
        db: AsyncSession,
        user_id: str,
        user_agent: Optional[str],
        ip_address: Optional[str]
    ) -> str:
        """Create new user session."""
        session = UserSession(
            user_id=user_id,
            session_token=secrets.token_urlsafe(32),
            user_agent=user_agent,
            ip_address=ip_address,
            created_at=datetime.utcnow(),
            expires_at=datetime.utcnow() + self.session_timeout,
            is_active=True
        )

        db.add(session)
        await db.flush()

        return str(session.id)

    async def _is_session_valid(
        self,
        db: AsyncSession,
        session_id: str
    ) -> bool:
        """Check if session is valid and active."""
        result = await db.execute(
            select(UserSession).where(
                and_(
                    UserSession.id == session_id,
                    UserSession.is_active == True,
                    UserSession.expires_at > datetime.utcnow()
                )
            )
        )
        return result.scalar_one_or_none() is not None

    async def _is_account_locked(
        self,
        db: AsyncSession,
        user_id: str
    ) -> bool:
        """Check if account is locked due to failed login attempts."""
        # This would check a security_events table
        # Simplified implementation
        return False

    async def _increment_failed_login_attempts(
        self,
        db: AsyncSession,
        user_id: str,
        ip_address: Optional[str]
    ) -> None:
        """Increment failed login attempts counter."""
        # Implementation would track failed attempts
        pass

    async def _reset_failed_login_attempts(
        self,
        db: AsyncSession,
        user_id: str
    ) -> None:
        """Reset failed login attempts counter."""
        # Implementation would reset counter
        pass

    async def _log_failed_login(
        self,
        db: AsyncSession,
        username: str,
        ip_address: Optional[str],
        reason: str
    ) -> None:
        """Log failed login attempt."""
        self.logger.warning(
            f"Failed login attempt - Username: {username}, "
            f"IP: {ip_address}, Reason: {reason}"
        )

    async def cleanup(self) -> None:
        """Clean up resources."""
        self.logger.info("AuthenticationService cleaned up")