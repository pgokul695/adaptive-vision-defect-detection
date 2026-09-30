"use client";

import * as React from "react";
import { User, me, login as apiLogin, logout as apiLogout, ApiError } from "@/lib/api";

interface AuthContextType {
  user: User | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  isAdmin: boolean;
  login: (data: { email: string; password: string }) => Promise<User>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<User | null>;
}

const AuthContext = React.createContext<AuthContextType | undefined>(undefined);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = React.useState<User | null>(null);
  const [isLoading, setIsLoading] = React.useState(true);

  const fetchUser = React.useCallback(async (): Promise<User | null> => {
    try {
      const currentUser = await me();
      setUser(currentUser);
      return currentUser;
    } catch (err: any) {
      // 401 simply means unauthenticated (guest); not a surfacing error
      setUser(null);
      return null;
    } finally {
      setIsLoading(false);
    }
  }, []);

  React.useEffect(() => {
    fetchUser();
  }, [fetchUser]);

  const handleLogin = React.useCallback(
    async (data: { email: string; password: string }): Promise<User> => {
      const response = await apiLogin(data);
      setUser(response.user);
      return response.user;
    },
    []
  );

  const handleLogout = React.useCallback(async (): Promise<void> => {
    try {
      await apiLogout();
    } catch {
      // Ignore network errors on logout
    } finally {
      setUser(null);
    }
  }, []);

  const value = React.useMemo<AuthContextType>(
    () => ({
      user,
      isLoading,
      isAuthenticated: !!user,
      isAdmin: user?.role === "admin",
      login: handleLogin,
      logout: handleLogout,
      refreshUser: fetchUser,
    }),
    [user, isLoading, handleLogin, handleLogout, fetchUser]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const context = React.useContext(AuthContext);
  if (!context) {
    throw new Error("useAuth must be used within an AuthProvider");
  }
  return context;
}
