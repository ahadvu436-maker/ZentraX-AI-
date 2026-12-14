import { useEffect, useState } from "react";
import { useRouter } from "next/router";
import Navbar from "@/components/Navbar";
import Sidebar from "@/components/Sidebar";
import ChatBox from "@/components/ChatBox";
import { fetchCurrentUser, getAuthToken, logout, sendChatMessage } from "@/services/api";

const NAV_LINKS = [
  { href: "/app", label: "Chat" },
  { href: "/", label: "Home" },
];

const makeLocalChat = (number) => ({ id: `local-chat-${number}`, title: "New conversation" });
const formatTime = (value) => {
  if (!value) return "";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? ""
    : date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
};

export default function AssistantPage() {
  const router = useRouter();
  const [user, setUser] = useState(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [chats, setChats] = useState([makeLocalChat(1)]);
  const [activeChatId, setActiveChatId] = useState("local-chat-1");
  const [conversationIds, setConversationIds] = useState({});
  const [messagesByChat, setMessagesByChat] = useState({});
  const [isLoading, setIsLoading] = useState(false);
  const [activeToolId, setActiveToolId] = useState(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [pageError, setPageError] = useState("");

  useEffect(() => {
    let active = true;
    if (!getAuthToken()) {
      router.replace("/login");
      setAuthChecked(true);
      return () => { active = false; };
    }
    fetchCurrentUser()
      .then((profile) => {
        if (active) {
          setUser({
            name: profile.full_name || profile.email,
            email: profile.email,
            initials: (profile.full_name || profile.email || "ZX")
              .split(/[\s@._-]+/).filter(Boolean).slice(0, 2).map((part) => part[0].toUpperCase()).join(""),
          });
        }
      })
      .catch(() => {
        logout();
        if (active) router.replace("/login");
      })
      .finally(() => {
        if (active) setAuthChecked(true);
      });
    return () => { active = false; };
  }, [router]);

  useEffect(() => {
    const media = window.matchMedia("(max-width: 1280px)");
    const apply = (event) => setSidebarCollapsed(event.matches);
    apply(media);
    media.addEventListener?.("change", apply);
    return () => media.removeEventListener?.("change", apply);
  }, []);

  const activeMessages = messagesByChat[activeChatId] || [];

  const handleNewChat = () => {
    const nextNumber = Date.now();
    const chat = makeLocalChat(nextNumber);
    setChats((current) => [chat, ...current]);
    setActiveChatId(chat.id);
    setPageError("");
  };

  const handleSendMessage = async (text) => {
    const targetChatId = activeChatId;
    const userMessage = {
      id: `${targetChatId}-${Date.now()}-user`,
      role: "user",
      content: text,
      timestamp: new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }),
    };
    setMessagesByChat((current) => ({
      ...current,
      [targetChatId]: [...(current[targetChatId] || []), userMessage],
    }));
    setChats((current) => current.map((chat) =>
      chat.id === targetChatId && chat.title === "New conversation"
        ? { ...chat, title: text.slice(0, 42) || "New conversation" }
        : chat
    ));
    setIsLoading(true);
    setPageError("");

    try {
      const response = await sendChatMessage(conversationIds[targetChatId] || null, text);
      const conversationId = response.conversation_id;
      if (conversationId) {
        setConversationIds((current) => ({ ...current, [targetChatId]: conversationId }));
      }
      const assistant = response.ai_message;
      if (!assistant?.content) throw new Error("The API returned an empty assistant message.");
      setMessagesByChat((current) => ({
        ...current,
        [targetChatId]: [
          ...(current[targetChatId] || []),
          {
            id: assistant.id || `${targetChatId}-${Date.now()}-assistant`,
            role: assistant.sender_type === "user" ? "user" : "assistant",
            content: assistant.content,
            timestamp: formatTime(assistant.created_at),
          },
        ],
      }));
    } catch (error) {
      setPageError(error.message || "Could not reach ZentraX. Check your backend connection.");
      setMessagesByChat((current) => ({
        ...current,
        [targetChatId]: [
          ...(current[targetChatId] || []),
          {
            id: `${targetChatId}-${Date.now()}-error`,
            role: "assistant",
            content: "I couldn't reach the ZentraX API. Please check the server connection and try again.",
          },
        ],
      }));
    } finally {
      setIsLoading(false);
    }
  };

  const handleLogout = async () => {
    await logout();
    router.replace("/login");
  };

  if (!authChecked || !user) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#0B0E14] text-sm text-slate-400">
        Connecting to your secure workspace…
      </div>
    );
  }

  return (
    <div className="flex h-screen min-h-0 w-full overflow-hidden bg-[#0B0E14]">
      <Sidebar
        chats={chats}
        activeChatId={activeChatId}
        onSelectChat={setActiveChatId}
        onNewChat={handleNewChat}
        tools={[]}
        activeToolId={activeToolId}
        onSelectTool={(toolId) => setActiveToolId((current) => current === toolId ? null : toolId)}
        onOpenSettings={() => setPageError("Settings are not available yet.")}
        user={user}
        encryptionActive
        collapsed={sidebarCollapsed}
        onCollapsedChange={setSidebarCollapsed}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <Navbar
          links={NAV_LINKS}
          encryptionActive
          user={user}
          onOpenSettings={() => setPageError("Settings are not available yet.")}
          onLogout={handleLogout}
        />
        {pageError && (
          <div role="alert" className="border-b border-amber-400/20 bg-amber-400/5 px-4 py-2 text-xs text-amber-200">
            {pageError}
          </div>
        )}
        <main className="min-h-0 flex-1">
          <ChatBox
            messages={activeMessages}
            onSendMessage={handleSendMessage}
            isLoading={isLoading}
            encryptionActive
            disabled={!user}
          />
        </main>
      </div>
    </div>
  );
}
