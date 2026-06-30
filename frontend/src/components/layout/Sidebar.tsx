import { NavLink } from 'react-router-dom';
import { LayoutDashboard, UploadCloud, Activity, BarChart2, FileText, Settings, Info } from 'lucide-react';
import { clsx } from 'clsx';
import { twMerge } from 'tailwind-merge';

const NAV_ITEMS = [
  { name: 'Dashboard', icon: LayoutDashboard, path: '/' },
  { name: 'Upload Data', icon: UploadCloud, path: '/upload' },
  { name: 'Pipeline Progress', icon: Activity, path: '/progress' },
  { name: 'Results & Visuals', icon: BarChart2, path: '/results' },
  { name: 'Reports', icon: FileText, path: '/reports' },
  { name: 'Settings', icon: Settings, path: '/settings' },
  { name: 'About VisionIR', icon: Info, path: '/about' },
];

export default function Sidebar() {
  return (
    <aside className="w-64 h-screen fixed left-0 top-0 border-r border-gray-800 bg-surface/80 backdrop-blur-xl z-50">
      <div className="flex h-16 items-center px-6 border-b border-gray-800">
        <div className="flex items-center gap-2 text-primary font-bold text-xl tracking-wider">
          <Activity className="w-6 h-6" />
          <span>VisionIR</span>
        </div>
      </div>
      <nav className="p-4 space-y-2 mt-4">
        {NAV_ITEMS.map((item) => (
          <NavLink
            key={item.name}
            to={item.path}
            className={({ isActive }) =>
              twMerge(
                clsx(
                  'flex items-center gap-3 px-4 py-3 rounded-xl transition-all duration-300 ease-in-out text-sm font-medium text-gray-400 hover:text-white hover:bg-white/5',
                  isActive && 'bg-primary/10 text-primary hover:bg-primary/20'
                )
              )
            }
          >
            <item.icon className="w-5 h-5" />
            {item.name}
          </NavLink>
        ))}
      </nav>
    </aside>
  );
}